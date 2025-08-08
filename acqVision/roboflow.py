
from roboflow import Roboflow

rf = Roboflow(api_key="TJWUiWdzJZAnAs8R62QZ")
project = rf.workspace("chaemunho").project("bulbdetection")
version = project.version(1)
dataset = version.download("yolov11")
