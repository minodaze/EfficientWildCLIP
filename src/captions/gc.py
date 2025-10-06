def read_file_to_list(file_path):
    """
    Read a text file and return its contents as a list where each line is an element.
    
    Args:
        file_path (str): Path to the text file
        
    Returns:
        list: List containing each line of the file as an element
    """
    try:
        with open(file_path, 'r') as file:
            # Read all lines and strip whitespace
            lines = [line.strip() for line in file.readlines()]
        return lines
    except FileNotFoundError:
        print(f"Error: File {file_path} not found")
        return []
    except Exception as e:
        print(f"Error reading file: {str(e)}")
        return []

file_path = "/home/tian.855/Camera_Trap_Search/snaphsot_serengeti_cropped_single_animals/captions/template_8.txt"
content_list = read_file_to_list(file_path)

content_list = content_list[:5]

csv_path = '/home/tian.855/Camera_Trap_Search/snaphsot_serengeti_cropped_single_animals/test_dataset_crops_single_animal_template_captions_T1T8T10.csv'
test_data = pd.read_csv(csv_path)

species = test_data['Species'].unique().tolist()
ages = ['young', 'adult']
behaviors = test_data['Behavior'].unique().tolist()
environments = ['woodland', 'grassland']
times = ['daytime', 'nighttime']

captions = []
# for species_name in species:
#     for age in ages:
#         for behavior in behaviors:
#             for environment in environments:
#                 for time in times:
#                     caption = f"A {age} {species_name} {behavior} in a {environment} environment during {time}"
#                     captions.append(caption)

for species_name in species:
    temp = content_list[1].replace("[spe]", species_name)