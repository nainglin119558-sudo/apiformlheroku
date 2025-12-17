from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import json
app=FastAPI()

origins=["*"]
app.add_middleware(
                   CORSMiddleware,
                   allow_origins=origins,
                   allow_credentials=True,
                   allow_methods=["*"],
                   allow_headers=["*"],)
diabets_model=pickle.load(open("train_model.sav","rb"))
class model_input(BaseModel):
    Pregnancies:int
    Glucose:int
    BloodPressure:int
    SkinThickness:int
    Insulin:int
    BMI:float
    DiabetesPedigreeFunction:float
    Age:int


@app.post("/diabetes_prediction")
def diabetes_predd(input_parameters:model_input):
    input_data=input_parameters.json()
    input_dir=json.loads(input_data)
    preg=input_dir["Preganancies"]
    glu=input_dir["Glucose"]
    bld=input_dir["BloodPressure"]
    skin=input_dir["SkinThickness"]
    BMI=input_dir["Insulin"]
    insulin=input_dir["Insulin"]
    dpf=input_dir["DiabetesPedigreeFunction"]
    Age=input_dir["Age"]
    input_list=[preg,glu,bld,skin,BMI,insulin,dpf,Age]
    prediction=diabets_model.predict([input_list])
    if (prediction[0]==0):
        return "The person is not diabetic"

    else:
        return "The person is diabetic"