AOT Anime Character Dataset
Overview:
The AOT Dataset is a curated collection of 4,041 high-quality images extracted from the anime Attack on Titan. It is designed to support research in computer vision, deep learning, and creative AI, with applications in:
•	Anime character recognition
•	Emotion and expression analysis
•	Motion and pose understanding
•	Scene understanding and re-identification
•	Domain adaptation and transfer learning
The dataset focuses on 14 prominent characters, with each class represented by a separate folder. All images are in PNG format with a consistent frame size of 1920 × 1080 pixels (Full HD).
Dataset Structure
The dataset is organized into 14 folders, each corresponding to a character (Class ID + Character Name). Images within each folder follow a consistent naming convention:
classID_imageID.png
For a visual example of folder organization, see the provided folder_hierarchy.txt file.
Metadata
A metadata.csv file is provided with the following fields:
•	class_id → e.g., 001
•	character_name → e.g., Eren Yeager
•	no_of_images 
•	file_naming_convention→ e.g., 001_001.png, 002_002.png…
This ensures that researchers can easily parse and load the dataset without manual inspection.
Technical Details
•	Format: PNG
•	Resolution: 1920 × 1080 (Full HD)
•	Total Images: 4,041
•	Number of Classes: 14
•	Collection Method: Screenshots captured manually at an approximate rate of 1 frame per 10 seconds of runtime. Only frames where a single target character was clearly visible were included. Frames with multiple characters, blur, or partially hidden characters were excluded.
Terms of Use
•	This dataset is intended solely for non-commercial, academic research purposes.
•	All rights to the original anime content belong to the creators and production studios (Kodansha, Wit Studio, MAPPA).
•	The dataset is a transformative resource created for scientific study and does not claim ownership of the original content.
•	Users must cite the dataset in any publications using it.
Citation
If you use this dataset in your research, please cite it as:
Imraj Khan, G., Anwar, H., Jan, Q., & Hussain, S. (2025). AOT: Anime Image Dataset for Character, Scene, Emotion Recognition and Beyond. Mendeley Data. https://doi.org/10.17632/fzrj2xc9rt.1




