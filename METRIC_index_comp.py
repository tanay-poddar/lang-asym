import os
import numpy as np
import pandas as pd
import nibabel as nib
import xlsxwriter

PATH = os.path.dirname(os.path.abspath(__file__))
os.chdir(PATH)
sheet0 = pd.read_excel((PATH + "\\asymm_labels.xlsx"), header=None)
NUM_LABELS = 126
cats = ["Association", "Commissural", "Projection", "Brainstem", "Limbic", "All"]
category_index = {cat : (2*i + NUM_LABELS, 2*i + NUM_LABELS + 1) for i, cat in enumerate(cats)}

for METRIC in ['FA', 'MD', 'RD', 'AD']:
    os.chdir(PATH)
    for WEEK in [str(33), str(36), str(39)]:
        #Load Atlas Label
        atlas_path = os.path.join(PATH, 'Skele_Atlas\\' + WEEK + 'wk_DTI_SS_atlas_labels.nii')
        niilabels = nib.load(atlas_path)
        imglabels = np.asanyarray(niilabels.dataobj)

        #LoMETRIC skeletonized METRIC
        if METRIC == 'MD':
            skele_path = os.path.join(PATH, 'Skele_Atlas\\' + 'all_TR_skeletonised_' + WEEK + 'wk.nii.gz')
        else:
            skele_path = os.path.join(PATH, 'Skele_Atlas\\' + 'all_' + METRIC + '_skeletonised_' + WEEK + 'wk.nii.gz')
        nii4D = nib.load(skele_path)
        img4D = np.asanyarray(nii4D.dataobj)
        if METRIC == 'MD':
            img4D = img4D / 3

        #Initialize METRIC and ASYM matricies
        avgMETRIC = np.zeros((NUM_LABELS + 2*len(cats), img4D.shape[3]))
        combavgMETRIC = np.zeros((NUM_LABELS//2 + len(cats), img4D.shape[3]))
        asym_mat = np.zeros((int(NUM_LABELS/2) + len(cats), img4D.shape[3]))

        #Helper for ASYM
        def asym_calc(label, subj):
            leftMETRIC = avgMETRIC[label-2, subj]
            rightMETRIC = avgMETRIC[label-1,subj]
            asym = (leftMETRIC - rightMETRIC) / (leftMETRIC + rightMETRIC)
            asym_mat[int((label-2)/2), subj] = asym
            #print("("+str(label-2)+","+str(subj)+")  " + str(asym_mat[int((label-2)/2), subj]))

        #Compute avgMETRIC for whole range, and calculates asym for alreMETRICy completed avgMETRIC
        for subj in range(img4D.shape[3]):
            subjMETRIC = img4D[:,:,:, subj]
            for label in range(NUM_LABELS):
                ind_METRIC = subjMETRIC[imglabels==(label+1)]
                METRIC_mean = np.mean(ind_METRIC[ind_METRIC != 0])
                if np.isnan(METRIC_mean):
                    METRIC_mean = 0
                avgMETRIC[label, subj] = METRIC_mean
                #print("("+str(label)+","+str(subj)+")  " + str(avgMETRIC[label, subj]))
                    
                if label % 2 == 0:
                    if label != 0:
                        asym_calc(label, subj)
                    ind_METRIC = []
                    ind_METRIC.extend(subjMETRIC[imglabels==(label+1)])
                    ind_METRIC.extend(subjMETRIC[imglabels==(label+2)])
                    ind_METRIC = np.array(ind_METRIC)
                    METRIC_mean = np.mean(ind_METRIC[ind_METRIC != 0])
                    if np.isnan(METRIC_mean):
                        METRIC_mean = 0
                    combavgMETRIC[label//2, subj] = METRIC_mean
                
            cat_labels = list(enumerate(list(sheet0.loc[:, 2])))
            for cat in list(category_index.keys())[:-2]:
                for label in category_index[cat]:
                    print("Checking: " + str(label) + " for " + cat)
                    i = label % 2
                    ind_METRIC = []
                    comb_METRIC = []
                    while i < len(cat_labels):
                        if cat_labels[i][1] == cat and (cat_labels[i][0] % 2) == (label % 2):
                            row = cat_labels[i][0]
                            ind_METRIC.extend(subjMETRIC[imglabels==(row+1)])
                            cat_labels.remove(cat_labels[i])
                            continue
                        i+=1
                    ind_METRIC = np.array(ind_METRIC)
                    METRIC_mean = np.mean(ind_METRIC[ind_METRIC != 0])
                    if np.isnan(METRIC_mean):
                        METRIC_mean = 0
                    avgMETRIC[label, subj] = METRIC_mean
                    if label % 2 == 0 and label != 0:
                        asym_calc(label, subj)
            cat_labels = list(enumerate(list(sheet0.loc[:, 2])))
            for cat in cats[:-2]:
                print("Checking: " + str(category_index[cat]) + " for " + cat)
                i = 0
                ind_METRIC = []
                while i < len(cat_labels):
                    if cat_labels[i][1] == cat and (cat_labels[i][0] % 2) == 0:
                        row = cat_labels[i][0]
                        ind_METRIC.extend(subjMETRIC[imglabels==(row+1)])
                        ind_METRIC.extend(subjMETRIC[imglabels==(row+2)])
                        cat_labels.remove(cat_labels[i])
                        cat_labels.remove(cat_labels[i])
                        continue
                    i+=1
                ind_METRIC = np.array(ind_METRIC)
                METRIC_mean = np.mean(ind_METRIC[ind_METRIC != 0])
                if np.isnan(METRIC_mean):
                    METRIC_mean = 0
                combavgMETRIC[category_index[cat][0]//2, subj] = METRIC_mean
                        
            for label in category_index['All']:
                ind_METRIC = subjMETRIC[(imglabels % 2) == (label % 2)]
                METRIC_mean = np.mean(ind_METRIC[ind_METRIC != 0])
                if np.isnan(METRIC_mean):
                    METRIC_mean = 0
                avgMETRIC[label, subj] = METRIC_mean
                if label % 2 == 0:
                    if label != 0:
                        asym_calc(label, subj)
                    ind_METRIC = subjMETRIC[np.logical_and(imglabels > 0, imglabels < NUM_LABELS+1)]
                    METRIC_mean = np.mean(ind_METRIC[ind_METRIC != 0])
                    if np.isnan(METRIC_mean):
                        METRIC_mean = 0
                    combavgMETRIC[category_index['All'][0]//2, subj] = METRIC_mean
                    
            for j, label in enumerate(category_index['Auditory']):
                WMT_AUDITORY = [24 + j, 26 + j, 44 + j, 56 + j]
                ind_METRIC = subjMETRIC[np.logical_or.reduce((imglabels == WMT_AUDITORY[0], imglabels == WMT_AUDITORY[1], imglabels == WMT_AUDITORY[2], imglabels == WMT_AUDITORY[3]))]
                METRIC_mean = np.mean(ind_METRIC[ind_METRIC != 0])
                if np.isnan(METRIC_mean):
                    METRIC_mean = 0
                avgMETRIC[label, subj] = METRIC_mean
                if label % 2 == 0:
                    if label != 0:
                        asym_calc(label, subj)
                    ind_METRIC = subjMETRIC[np.logical_or.reduce((imglabels == WMT_AUDITORY[0], imglabels == WMT_AUDITORY[0]+1, 
                                                                imglabels == WMT_AUDITORY[1], imglabels == WMT_AUDITORY[1]+1, 
                                                                imglabels == WMT_AUDITORY[2], imglabels == WMT_AUDITORY[2]+1, 
                                                                imglabels == WMT_AUDITORY[3], imglabels == WMT_AUDITORY[3]+1))]
                    METRIC_mean = np.mean(ind_METRIC[ind_METRIC != 0])
                    if np.isnan(METRIC_mean):
                        METRIC_mean = 0
                    combavgMETRIC[category_index['Auditory'][0]//2, subj] = METRIC_mean
            print ("Finished with subj #" + str(subj+1) + " out of " + str(img4D.shape[3]))

        #Calculate asym for first and last avgMETRICs
        for subj in range(img4D.shape[3]):
            for label in [0, NUM_LABELS]:
                asym_calc(label, subj)

        os.chdir(os.path.join(PATH, METRIC))
        #Write to excel
        xl = 'wk' + str(WEEK) + 'avg' + str(METRIC) + '_asym_TZ.xlsx'

        wrkbook = xlsxwriter.Workbook(xl)
        wrksheet1 = wrkbook.add_worksheet('Avg' + METRIC)
        wrksheet2 = wrkbook.add_worksheet('ASYM')
        wrksheet3 = wrkbook.add_worksheet('COMBAVG' + METRIC)

        for row in range(avgMETRIC.shape[0]):
            for col in range(avgMETRIC.shape[1]):
                try:
                    wrksheet1.write(row,col, avgMETRIC[row,col])
                except:
                    wrksheet1.write(row,col, "NaN")

        for row in range(asym_mat.shape[0]):
            for col in range(asym_mat.shape[1]):
                try:
                    wrksheet2.write(row,col, asym_mat[row,col])
                except:
                    wrksheet2.write(row,col, "NaN")
        
        for row in range(combavgMETRIC.shape[0]):
            for col in range(combavgMETRIC.shape[1]):
                try:
                    wrksheet3.write(row,col, combavgMETRIC[row,col])
                except:
                    wrksheet3.write(row,col, "NaN")
                
        wrkbook.close()
        print("Finished with week " + WEEK + " and metric " + METRIC)