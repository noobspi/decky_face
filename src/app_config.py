from typesafe_config import ConfigModel

class AppConfig(ConfigModel):
    app_name:str
    dnn_path:str
    dnn_min_confidence:float
    face_roi_size_rel: float
    person_db_file: str
    data_faces_trainied_models:str
    data_faces_path:str

#conf = AppConfig.load(toml_files=['conf.toml'])

