import numpy as np
import os
import cv2
data = np.load("/data2/liufy/rPPG/mini_MMPD_Process/MMPD_SizeW72_SizeH72_ClipLength180_DataTypeDiffNormalized_Standardized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse/subject1_L1_MO1_E1_S4_GE1_GL1_H2_MA2_input0.npy")
print(data.shape)
output_dir = 'frames_MMPD1'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
for i in range(128):
    if i %20 == 0:
        image = data[i][:,:,:3]
        image = cv2.normalize(image, None, 0, 255,cv2.NORM_MINMAX)
        # image = image.astype(np.uint8)  # 转换为 uint8 类型
        # image = cv2.cvtColor(image,cv2.COLOR_RGB2BGR)
        file_name = os.path.join(output_dir,f'frame_diff_{i}.png')
        cv2.imwrite(file_name,image)