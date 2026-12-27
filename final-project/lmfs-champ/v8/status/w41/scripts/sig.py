from transformers import AutoModel,AutoImageProcessor
from PIL import Image
import torch
torch.set_num_threads(4)
d='../DNR/weights/uso-hoeido-base/siglip'
m=AutoModel.from_pretrained(d,local_files_only=True).eval()
p=AutoImageProcessor.from_pretrained(d,local_files_only=True)
with torch.no_grad():
 y=m.vision_model(**p(images=Image.new('RGB',(384,384),'blue'),return_tensors='pt')).pooler_output
 print(m.config.vision_config.image_size,m.config.vision_config.patch_size,y.shape,torch.isfinite(y).all())
