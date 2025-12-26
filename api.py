from fastapi import FastAPI, HTTPException,Depends
from pydantic import BaseModel

from inference import infeer 
app = FastAPI(title="Machine Failure Prediction API")

class MachineInput(BaseModel):
    footfall: float
    AQ: float
    USS: float
    CS: float
    VOC: float
    RP: float
    IP: float
    Temperature: float
    tempMode: float

@app.post("/predict")
async def predict(data: MachineInput = Depends()):
    try:
        x_input = data.dict()

        label = infeer(x_input)

        return {
            "prediction": label
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

