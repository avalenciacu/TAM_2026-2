import sys
from pathlib import Path
import unittest
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import pandas_analysis, arnes, RECHAZO
class Tests(unittest.TestCase):
    def test_margen(self):
        d=pd.DataFrame({"producto":["A","B"],"ventas":[120,340],"costos":[60,200]})
        self.assertEqual(pandas_analysis(d,"margen").iloc[0]["producto"],"B")
    def test_no_codigo(self):
        with self.assertRaises(ValueError):
            pandas_analysis(pd.DataFrame({"producto":["A"],"ventas":[1],"costos":[0]}),"exec")
    def test_arnes(self):
        class Fake:
            def chat(self,model,messages):
                return {"content":"SI" if "RETIE" in messages[-1]["content"] else "NO"}
        self.assertTrue(arnes(Fake(),"m","RETIE"))
        self.assertFalse(arnes(Fake(),"m","capital de Francia"))
if __name__=="__main__": unittest.main()
