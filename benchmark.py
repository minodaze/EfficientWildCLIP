# import pandas as pd
# import ast
# import json

# # Load the CSV file
# test_data = pd.read_csv('/home/tian.855/wildclip/data/test_dataset.csv')

# # Initialize a new column 'position' with default value
# test_data['position'] = 'None'

# # Iterate over each row in the DataFrame
# for index, row in test_data.iterrows():
#     row_dict = row.to_dict()
#     detections = ast.literal_eval(row_dict['detections'])
#     bbox = detections['bbox']
    
#     if bbox[2] >= 0.8 or bbox[3] >= 0.8:
#         test_data.at[index, 'position'] = 'None'
#         continue
#     if bbox[0] < 0.1:  # x < 0.1 left
#         test_data.at[index, 'position'] = 'left'
#     elif 0.1 <= bbox[0] <= 0.2:  # 0.1 <= x <= 0.2
#         if bbox[0] + bbox[2] < 0.5:
#             test_data.at[index, 'position'] = 'left'
#         else:
#             test_data.at[index, 'position'] = 'middle'
#     elif 0.2 < bbox[0] < 0.5:  # 0.2 < x < 0.5
#         test_data.at[index, 'position'] = 'middle'
#     elif 0.5 <= bbox[0] <= 0.7:  # 0.5 <= x <= 0.7
#         if bbox[2] < 0.3:
#             test_data.at[index, 'position'] = 'middle'
#         else:
#             test_data.at[index, 'position'] = 'right'
#     else:
#         test_data.at[index, 'position'] = 'right'

# # Save the updated DataFrame to a new CSV file
# output_file = '/home/tian.855/wildclip/data/test_dataset.csv'
# test_data.to_csv(output_file, index=False)

# print(f"Updated data saved to {output_file}")

import pandas as pd
import ast
import json
import os

# Load the CSV file
train_data = pd.read_csv('/home/tian.855/wildclip/dataset/test_dataset_crops_single_animal_template_captions_T1T8T10.csv')
root_path = '/research/nfs_chao_209/snapshot/snaphsot_serengeti_cropped_single_animals'

train_data['FullImagePath'] = train_data['crop_path'].apply(lambda x: os.path.join(root_path, x))

# Filter rows where the file exists
train_data = train_data[train_data['FullImagePath'].apply(os.path.exists)]

# Drop the 'FullImagePath' column if not needed anymore
train_data.drop(columns=['FullImagePath'], inplace=True)

# Save the filtered dataset if needed
train_data.to_csv('/home/tian.855/wildclip/dataset/test_dataset_crops_single_animal_template_captions_T1T8T10.csv', index=False)
