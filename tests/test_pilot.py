"""Synthetic counts only. Ensure frequent voters cannot dominate the estimate."""
from unittest import TestCase
from backend.pilot_report import report, FIELDS

def row(code,p,b,t,done=1):
    return dict(zip(FIELDS,[code,done,p,b,t,0]))

class Pilot(TestCase):
    def test_equal_participants(self):
        r=report([row("a",10,0,0),row("b",0,1,0,0),row("c",0,0,1),row("d",0,0,0)])
        self.assertEqual(r["equal_person_score"],.5)
        self.assertEqual(r["zero_choices"],1)
        self.assertEqual(r["completed"],3)
        self.assertEqual(r["with_choices"],3)
        self.assertEqual(r["interval95"],[0.,1.])
    def test_empty_or_invalid(self):
        self.assertIsNone(report([row("a",0,0,0)])["equal_person_score"])
        for rows in ([],[row("a",1,1,1)]*2,[row("a",11,0,0)],[row("a",0,-1,0)]):
            with self.assertRaises(ValueError):report(rows)
