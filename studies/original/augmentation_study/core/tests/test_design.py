import unittest
from common import conditions,DUPLICATES,EMPTY_TRAIN,EMPTY_VAL

class DesignTests(unittest.TestCase):
    def test_all_eight_combinations(self):
        c=conditions();self.assertEqual(len(c),8)
        self.assertEqual(len({(r['remove_duplicates'],r['remove_empty'],r['augmentation']) for r in c}),8)
        self.assertEqual([x['n_train'] for x in c],[175,175,173,173,173,173,171,171])
        for r in c:
            self.assertNotIn(EMPTY_VAL,r['exclude'])
            self.assertEqual(set(r['exclude']),set((DUPLICATES if r['remove_duplicates'] else [])+(EMPTY_TRAIN if r['remove_empty'] else [])))

if __name__=='__main__':unittest.main()
