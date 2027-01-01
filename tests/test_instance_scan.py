"""Offline tests for routing and mask ownership."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from PIL import Image
from backend import instance_scan
from backend import auto_scan


class Masks(TestCase):
    def test_overlapping_boxes_and_two_shoes(self):
        data = np.zeros((5, 100, 80), dtype=np.float32)
        data[0, 50:85, 20:60] = 1
        data[1, 10:45, 20:60] = 1
        data[2, 86:95, 15:30] = 1
        data[3, 86:95, 50:70] = 1
        data[4, 12:45, 20:60] = 1
        masks = SimpleNamespace(data=SimpleNamespace(cpu=lambda:SimpleNamespace(numpy=lambda:data)))
        boxes = SimpleNamespace(cls=np.array([2,0,4,4,0]),conf=np.array([.8,.9,.85,.68,.65]))
        result = SimpleNamespace(masks=masks, boxes=boxes, names=dict(enumerate(instance_scan.PARTS)))
        items = list(instance_scan.crops(Image.new("RGB",(80,100),"blue"),result))
        self.assertEqual([p for p,_,_ in items],["Top","Bottom","Footwear"])
        shoes = items[-1][-1]
        self.assertEqual(shoes.size,(55,9))
        self.assertEqual(shoes.getpixel((20,4)),(0,0,255,0))

    def test_empty_returns_to_original_scanner(self):
        image = Image.new("RGB",(60,60))
        with patch("backend.instance_scan.propose",return_value=[]), patch("backend.auto_scan.legacy") as fallback:
            auto_scan.detect(image,image,False)
            fallback.assert_called_once_with(image,image,False)

    def test_predictor_released_on_failure(self):
        with patch("backend.instance_scan.WEIGHTS") as weights, patch("backend.instance_scan.load_detector") as load:
            weights.is_file.return_value=True
            load.return_value.predict.side_effect=RuntimeError("unavailable")
            with self.assertLogs("backend.instance_scan",level="WARNING"):
                self.assertEqual(instance_scan.propose(Image.new("RGB",(120,120))),[])
            self.assertIsNone(load.return_value.predictor)


class CategoryRouting(TestCase):
    def test_cross_menu_corrections(self):
        from backend.category_routing import verified_part
        for before, after, label in [('Top','Bottom','jeans'),
                                     ('Bottom','Footwear','shoes'),
                                     ('Top','Footwear','sandals')]:
            self.assertEqual(verified_part(before,after,.065,dict(label=label,accepted=True)),after)

    def test_guardrails(self):
        from backend.category_routing import verified_part
        probe = dict(label='shoes', accepted=True)
        self.assertEqual(verified_part('Top','Footwear',.02,probe),'Top')
        self.assertEqual(verified_part('Top','Bottom',.1,probe),'Top')
        self.assertEqual(verified_part('Outerwear','Top',.1,None),'Outerwear')
        self.assertEqual(verified_part('Bottom','Single item',.1,None),'Bottom')
        self.assertEqual(verified_part('Top','Bottom',.04,None),'Top')
        self.assertEqual(verified_part('Top','Bottom',.07,None),'Bottom')

    def test_bags_require_clear_evidence(self):
        from backend.category_routing import verified_part, bag_margin
        gap = bag_margin([.28,.29,.24,.27,.22,.19,.23,.21,.22,.20])
        self.assertEqual(verified_part("Bottom","Single item",.1,None,gap),"Bag")
        self.assertEqual(verified_part("Bottom","Single item",.1,None,.02),"Bottom")
        self.assertEqual(verified_part("Top","Footwear",.08,None,gap),"Footwear")

    def test_two_best_labels_can_share_one_family(self):
        from backend.category_routing import family_scores
        group, gap = family_scores(['shoes','sandals','shorts'],[.30,.29,.21])
        self.assertEqual(group, 'Footwear')
        self.assertAlmostEqual(gap, .09)

    def test_only_one_mask_can_switch_menus(self):
        region = Image.new('RGBA',(80,100),'blue')
        crops = [('Top',.72,region),('Bottom',.85,region)]
        with patch('backend.attributes.attributes',side_effect=lambda *a,**kw:[{'evidence':{}}]) as attr:
            auto_scan.describe(crops,False)
            self.assertTrue(all(c.kwargs['worn'] for c in attr.call_args_list))
            self.assertTrue(all(not c.kwargs['verify_family'] for c in attr.call_args_list))
            auto_scan.describe(crops[:1],False)
            self.assertTrue(attr.call_args.kwargs['verify_family'])
            self.assertFalse(attr.call_args.kwargs['worn'])


class ProductClassifier(TestCase):
    def test_ignore_low_resolution_or_busy_background(self):
        from backend.product_scan import studio
        self.assertFalse(studio(Image.new("RGB",(80,100),"white")))
        self.assertFalse(studio(Image.new("RGB",(240,240),"navy")))
        product = Image.new("RGB",(240,240),"white")
        product.paste("blue",(40,20,200,220))
        self.assertTrue(studio(product))

    def test_clipped_product_needs_white_corners_and_single_mask(self):
        from backend.product_scan import studio, verify
        image = Image.new("RGB",(240,240),"white")
        image.paste("black",(50,0,190,240))
        self.assertFalse(studio(image))
        self.assertTrue(studio(image, allow_clipped=True))
        with patch("backend.phone.scan_model") as model:
            for masks in ([], [None, None]):
                self.assertIsNone(verify(image, masks, {}))
            model.assert_not_called()
        image.paste("black",(0,0,12,12))
        self.assertFalse(studio(image, allow_clipped=True))

    def test_close_product_vote_requires_weak_isolated_mask(self):
        from backend.product_scan import resolve, LABELS
        import torch
        head = dict(labels=LABELS,head=torch.eye(7),center=torch.zeros(7),threshold=.42)
        vector = torch.tensor([.2,0,0,.45,0,0,0])
        weak = [("Top",.70,None)]
        self.assertEqual(resolve(vector, head, weak, True)["label"],"One piece")
        for masks in ([], weak*2, [("Top",.80,None)], [("One piece",.6,None)]):
            self.assertIsNone(resolve(vector, head, masks, True))
        self.assertIsNone(resolve(vector, head, weak, False))
        self.assertIsNone(resolve(vector*.5, head, weak, True))
        self.assertIsNone(resolve(torch.tensor([0.,0,0,0,0,0,1.]), head, weak, True))
        self.assertEqual(head["threshold"],.42)

    def test_footwear_merge_needs_three_votes(self):
        from backend.product_scan import consensus
        shoe = dict(label="Footwear")
        top = dict(label="Top")
        self.assertEqual(consensus([shoe,shoe,shoe]),shoe)
        self.assertIsNone(consensus([top,shoe,shoe]))
        self.assertIsNone(consensus([shoe,shoe,None]))
        self.assertIsNone(consensus([top,top,top]))

    def test_head_abstains_on_unknown_or_small_gap(self):
        from backend.product_scan import predict, LABELS
        import torch
        state = dict(labels=LABELS,head=torch.eye(7),center=torch.zeros(7),threshold=.3)
        self.assertIsNone(predict(torch.tensor([0,0,0,0,1,.8,0]),state))
        self.assertIsNone(predict(torch.tensor([0,0,0,0,0,0,1]),state))
        self.assertEqual(predict(torch.tensor([0,0,0,0,1,0,0]),state)["label"],"Footwear")

    def test_original_segmentation_and_pixels_preserved(self):
        region = Image.new("RGBA",(120,120),"grey")
        with patch("backend.attributes.attributes",return_value=[{"evidence":{},"predicted":{"Color":"Grey"}}]) as attr:
            row, = auto_scan.describe_product(region.convert("RGB"),[("Bottom",.7,region)],
                                              dict(label="Footwear"),False)
            self.assertIs(row["region"],region)
            self.assertEqual(attr.call_args.args[1],"Footwear")
            self.assertFalse(attr.call_args.kwargs["verify_family"])
            self.assertEqual(row["evidence"]["Segmentation"]["label"],"YOLO11s-seg / Bottom")

    def test_unavailable_and_multi_layer_inputs_do_not_load_clip(self):
        from backend.product_scan import verify
        image = Image.new("RGB",(240,240),"white")
        with patch("backend.phone.load_model") as get_model:
            self.assertIsNone(verify(image,[],None))
            self.assertIsNone(verify(image,[None]*3,{}))
            get_model.assert_not_called()

    def test_shoe_override_keeps_the_original_choice(self):
        row = dict(predicted={"Type":"Boots"}, alternatives={"Type":"Sneakers"},
                   evidence={}, menus={})
        auto_scan.apply_shoe_type(row, {"label":"Sneakers", "accepted":True})
        self.assertEqual(row["predicted"]["Type"],"Sneakers")
        self.assertEqual(row["alternatives"]["Type"],"Boots")
        self.assertEqual(row["evidence"]["Footwear"]["original"],"Boots")
        self.assertIn("Flats",row["menus"]["Type"])
        row.update(predicted={"Type":"Shoes"}, alternatives={"Type":"Flats"})
        auto_scan.apply_shoe_type(row, {"label":"Flats", "accepted":True})
        self.assertNotIn("Type",row["alternatives"])

    def test_shoe_labels_require_one_clear_type(self):
        from ml.train_shoe_types import shoe_label
        row = {"semantic_category":"shoes", "title":"White leather trainers", "url_name":""}
        self.assertEqual(shoe_label(row),"Sneakers")
        row.update(url_name="sneakers-and-boots")
        self.assertIsNone(shoe_label(row))
        row.update(semantic_category="tops", url_name="")
        self.assertIsNone(shoe_label(row))

    def test_disabled_or_broken_product_weights_leave_fallback_available(self):
        from backend import product_scan
        import torch
        import os
        self.addCleanup(product_scan.load_head.cache_clear)
        with patch.object(product_scan,"WEIGHTS") as path, patch.object(torch,"load") as load:
            path.is_file.return_value=True
            for flag in ("DS_PRODUCT_SCAN", "DS_INSTANCE_SCAN"):
                with patch.dict(os.environ,{flag:"0"}):
                    product_scan.load_head.cache_clear()
                    self.assertIsNone(product_scan.load_head())
                    load.assert_not_called()
            with patch.dict(os.environ,{"DS_PRODUCT_SCAN":"1","DS_INSTANCE_SCAN":"1"}):
                product_scan.load_head.cache_clear()
                load.return_value=dict(labels=product_scan.LABELS,head=torch.ones(512,7),
                                       threshold=.3,center=torch.full((512,),float("nan")))
                with self.assertLogs("backend.product_scan",level="WARNING"):
                    self.assertIsNone(product_scan.load_head())
                load.assert_called_once_with(path,map_location="cpu",weights_only=True)


class CropQuality(TestCase):
    def test_fill_small_enclosed_product_holes_only(self):
        from backend.cutouts import restore_product_detail
        region = Image.new("RGBA",(100,100),"brown")
        region.paste((90,40,20,0),(22,32,28,40))
        region.paste((255,255,255,0),(30,32,36,40))
        region.paste((30,20,10,0),(60,60,80,80))
        region.paste((90,40,20,0),(0,0,3,3))
        result = restore_product_detail(region)
        self.assertEqual(region.convert("RGB").tobytes(),result.convert("RGB").tobytes())
        self.assertEqual(region.getpixel((23,33))[3],0)
        self.assertEqual(result.getpixel((23,33))[3],255)
        for pt in ((30,34),(62,68),(1,1)):
            self.assertEqual(result.getpixel(pt)[3],0)

    def test_sparse_fragments_need_a_strong_matching_layer(self):
        sparse = Image.new("RGBA",(80,100))
        sparse.paste("white",(0,0,5,80))
        full = Image.new("RGBA",(100,120),"black")
        fragment = ("Top",.41,sparse)
        main = ("Top",.92,full)
        self.assertEqual(instance_scan.usable_layers([main,fragment]),[main])
        for other in (("Top",.4,full),("Bottom",.9,full)):
            self.assertEqual(len(instance_scan.usable_layers([other,fragment])),2)
        self.assertEqual(len(instance_scan.usable_layers([main,("Top",.82,sparse)])),2)
        self.assertEqual(len(instance_scan.usable_layers([main,("Top",.33,full)])),2)

    def test_flat_top_needs_all_three_signals_to_displace_a_dress(self):
        from backend.category_routing import verified_part
        yes = dict(accepted=True,label="T-shirt")
        self.assertEqual(verified_part("One piece","Top",.065,yes,crop_group="Top"),"Top")
        for gap,probe,group in [(.065,None,"Top"),(.05,yes,"Top"),(.08,yes,None),
                                (.08,dict(accepted=True,label="dress"),"Top")]:
            self.assertEqual(verified_part("One piece","Top",gap,probe,crop_group=group),"One piece")


class PromptCache(TestCase):
    def test_cache_requires_checkpoint_and_exact_prompts(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from safetensors.torch import save_file
        from backend import phone
        import torch
        self.addCleanup(phone.fixed_text.cache_clear)
        with TemporaryDirectory() as d:
            path = Path(d)/"cache.safetensors"
            values = ("a jacket", "a shirt")
            forms = ("a photo of {}",)
            key = phone.text_key(values, forms)
            self.assertNotEqual(key, phone.text_key(values[::-1], forms))
            self.assertNotEqual(key, phone.text_key(values, ("a person wearing {}",)))
            vectors = torch.ones((len(values),512))
            save_file({key:vectors},path,metadata={"checkpoint":"ours"})
            with patch.object(phone,"TEXT_CACHE",path), patch.object(phone,"checkpoint_digest") as digest:
                digest.return_value = "ours"
                phone.fixed_text.cache_clear()
                self.assertTrue(torch.equal(phone.text_vectors(None,"cpu",values,forms),vectors))
                digest.return_value = "different"
                phone.fixed_text.cache_clear()
                with self.assertLogs("backend.phone",level="WARNING"):
                    self.assertEqual(phone.fixed_text(),{})
                path.write_bytes(b"invalid")
                phone.fixed_text.cache_clear()
                with self.assertLogs("backend.phone",level="WARNING"):
                    self.assertEqual(phone.fixed_text(),{})

    def test_uncached_values_fall_back_without_writing(self):
        from backend import phone
        import torch
        vectors = torch.ones((2,512))
        with patch.object(phone,"fixed_text",return_value={}), patch.object(phone,"tokenizer") as tokenizer, \
                patch.object(phone,"encode_batch",return_value=vectors) as encode:
            tokenizer.return_value.return_value = torch.ones((2,4))
            output = phone.text_vectors(None,"cpu",("an unseen label",),phone.DETAIL_TEMPLATES)
            self.assertEqual(output.shape,(1,512))
            encode.assert_called_once()


class ShoeColors(TestCase):
    def test_neutral_changes_only_for_strong_brightness_patterns(self):
        from backend.palette import shoe_neutral
        self.assertEqual(shoe_neutral("Grey",[44,160,204,226,237]),"White")
        self.assertEqual(shoe_neutral("Grey",[21,32,63,81,140]),"Black")
        self.assertEqual(shoe_neutral("Grey",[100,155,180,221,251]),"Grey")
        self.assertEqual(shoe_neutral("Grey",[202]*5),"Grey")
        self.assertEqual(shoe_neutral("Beige",[100,160,204,226,237]),"Beige")

    def test_background_cannot_turn_grey_shoes_white(self):
        from backend.palette import footwear_color
        region = Image.new("RGBA",(150,150),(255,255,255,0))
        region.paste("grey",(30,40,90,110))
        self.assertEqual(footwear_color(region,"Grey"),"Grey")
        self.assertEqual(footwear_color(region.convert("RGB"),"Grey"),"Grey")


class PartialGarment(TestCase):
    def test_top_edge_offers_skirt_without_imaginary_sleeves(self):
        data = np.zeros((1,100,80),dtype=np.float32)
        data[0,:87,12:55]=1
        masks = SimpleNamespace(data=SimpleNamespace(cpu=lambda:SimpleNamespace(numpy=lambda:data)))
        boxes = SimpleNamespace(cls=np.array([3]),conf=np.array([.8]))
        result = SimpleNamespace(masks=masks,boxes=boxes,names=dict(enumerate(instance_scan.PARTS)))
        im=Image.new("RGB",(80,100),"blue")
        crops = list(instance_scan.crops(im,result))
        values = {"Type":"Dress","Neckline":"Crew","Fit":"Regular","Sleeves":"Long"}
        row = dict(predicted=values.copy(),evidence={"Fit":{}},menus=values.copy(),alternatives=values.copy())
        with patch("backend.attributes.attributes",return_value=[row]):
            record, = auto_scan.describe(crops,False)
        self.assertIn("Partial",record["evidence"])
        self.assertEqual(record["predicted"],{"Type":"Dress"})
        self.assertIn("Skirt",record["menus"]["Type"])
        self.assertNotIn("Fit",record["evidence"])
        data[0,:12]=0
        crop, = instance_scan.crops(im,result)
        self.assertFalse(crop[2].info["upper_edge"])
