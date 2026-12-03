import os
import numpy as np
import pandas as pd


PATH = os.path.dirname(os.path.abspath(__file__))
os.chdir(PATH)
sheet0 = pd.read_excel((PATH + "\\asymm_labels.xlsx"), header=None)
behavioral_data = pd.read_excel((PATH + "\\behavioral_data.xlsx"))
weeks = [33, 36, 39]
NUM_LABELS = 126
cats = ["Association", "Commissural", "Projection", "Brainstem", "Limbic", "All", "Auditory"]
category_index = {cat : (2*i + NUM_LABELS, 2*i + NUM_LABELS + 1) for i, cat in enumerate(cats)}

#Retrieves the data for a given label index or category
def retrieve_data(METRIC, LABEL, df):
    METRICy_left = []
    METRICy_right = []
    METRICy = []
    ASYMy = []
    abr = ""
    for wk in weeks:
        sheet1 = pd.read_excel((PATH + "\\" + METRIC + "\\wk" + str(wk) + "avg" + METRIC + "_asym_TZ.xlsx"), sheet_name="Avg" + METRIC, header=None)
        sheet2 = pd.read_excel((PATH + "\\" + METRIC + "\\wk" + str(wk) + "avg" + METRIC + "_asym_TZ.xlsx"), sheet_name="ASYM", header=None)
        sheet3 = pd.read_excel((PATH + "\\" + METRIC + "\\wk" + str(wk) + "avg" + METRIC + "_asym_TZ.xlsx"), sheet_name="COMBAVG" + METRIC, header=None)

        if type(LABEL) == int and LABEL < NUM_LABELS:
            abr = sheet0.loc[LABEL][1].upper()
            METRICy_left.extend(list(sheet1.loc[LABEL]))
            METRICy_right.extend(list(sheet1.loc[LABEL+1]))
            ASYMy.extend(list(sheet2.loc[int(LABEL/2)]))
            METRICy.extend(list(sheet3.loc[int(LABEL/2)]))
        else:
            if LABEL == category_index["Auditory"][0]:
                abr = "Auditory"
                LABEL = "Auditory"
            elif LABEL == category_index["All"][0]:
                abr = "All"
                LABEL = "All"
            elif LABEL == category_index["Association"][0]:
                abr = "Association"
                LABEL = "Association"
            elif LABEL == category_index["Commissural"][0]:
                abr = "Commissural"
                LABEL = "Commissural"
            elif LABEL == category_index["Projection"][0]:
                abr = "Projection"
                LABEL = "Projection"
            elif LABEL == category_index["Brainstem"][0]:
                abr = "Brainstem"
                LABEL = "Brainstem"
            elif LABEL == category_index["Limbic"][0]:
                abr = "Limbic"
                LABEL = "Limbic"
            else:
                abr = LABEL
            METRICy_left.extend(list(sheet1.loc[category_index[LABEL][0]]))
            METRICy_right.extend(list(sheet1.loc[category_index[LABEL][1]]))
            ASYMy.extend(list(sheet2.loc[int(category_index[LABEL][0]/2)]))
            METRICy.extend(list(sheet3.loc[int(category_index[LABEL][0]/2)]))
    
    df[METRIC+"_"+abr+"_L"] = METRICy_left
    df[METRIC+"_"+abr+"_R"] = METRICy_right
    df[METRIC+"_"+abr+"_ASYM"] = ASYMy
    df[METRIC+"_"+abr+"_AVG"] = METRICy
    return df
        
def retrieve_behavioral_data(df):
    df.loc[list(behavioral_data["Hao Baby ID"]), "DOB_age"] = list(behavioral_data["DOB birth age (weeks)"])
    df.loc[list(behavioral_data["Hao Baby ID"]), "Cognitive"] = list(behavioral_data["Bayley Cognitive Composite"])
    df.loc[list(behavioral_data["Hao Baby ID"]), "Language"] = list(behavioral_data["Bayley Language Composite"])
    df.loc[list(behavioral_data["Hao Baby ID"]), "Motor"] = list(behavioral_data["Bayley Motor Composite"])
    df.loc[list(behavioral_data["Hao Baby ID"]), "Adjust_Age"] = list(behavioral_data["Bayley adjust age (months)"])
    return df

WMT_AUDITORY = [24, 26, 44, 56, category_index["Auditory"][0]]

WMT = list(range(0,32,2))
WMT.extend(list(range(40,58,2)))
WMT.append(62)
WMT.extend([category_index["Association"][0], category_index["Commissural"][0], category_index["Projection"][0], 
        category_index["Brainstem"][0], category_index["Limbic"][0], category_index["All"][0], category_index["Auditory"][0]])


sheet3 = pd.read_excel((PATH + "\\asymm_data_info_Feb0822.xlsx"))
sheet3.set_index("BabyID", inplace=True)
sheet3 = retrieve_behavioral_data(sheet3)
for metric in ["FA", "MD", "RD", "AD"]:
    for label in WMT:
        sheet3 = retrieve_data(metric, label, sheet3)

sheet3.to_excel("Asymmetry All DataFrame.xlsx")

