import os
import uuid
import base64
import shutil
import logging
from fastapi import FastAPI, UploadFile, File, Form, Request, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

# Import your custom modules
from utils.model_loader import get_models
from pipeline.main_workflow import run_pipeline  # Ensure this path matches your file
from config.config import OUTPUT_JSON_DIR

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SceneSenseAPI")

app = FastAPI(title="SceneSense AI API")

# Setup Templates & Static Files
templates = Jinja2Templates(directory="templates")
# app.mount("/static", StaticFiles(directory="static"), name="static") # Uncomment if you use a static folder

# 1. Initialize the AI Engine (Warm Start)
# This loads weights into VRAM before the first request arrives
vision_engine = get_models()

@app.get("/", response_class=HTMLResponse)
async def serve_index(request: Request):
    """Serves the Bootstrap frontend."""
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/analyze")
async def analyze_endpoint(
    file: UploadFile = File(...), 
    seg_model: str = Form("yolov8")
):
    """
    Main API endpoint: Receives image, runs pipeline, returns JSON + Base64 Image.
    """
    # Create unique job ID
    job_id = f"job_{uuid.uuid4().hex[:8]}"
    
    # Create temporary file path
    temp_dir = "temp_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    file_ext = os.path.splitext(file.filename)[1]
    temp_path = os.path.join(temp_dir, f"{job_id}{file_ext}")

    try:
        # Save uploaded file
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # 2. Execute Pipeline (Injecting the pre-loaded vision_engine)
        # This function returns the standard JSON dictionary
        result = run_pipeline(
            image_path=temp_path, 
            job_id=job_id, 
            seg_model=seg_model, 
            engine=vision_engine
        )

        # 3. Read the Visualization Image and convert to Base64
        # (Assuming your pipeline saves the visual to OUTPUT_JSON_DIR)
        vis_image_path = os.path.join(OUTPUT_JSON_DIR, f"{job_id}_scene_visual.png")
        
        vis_base64 = ""
        if os.path.exists(vis_image_path):
            with open(vis_image_path, "rb") as img_file:
                vis_base64 = base64.b64encode(img_file.read()).decode("utf-8")
        
        # Attach the image to the response
        result["visualization_base64"] = vis_base64

        return JSONResponse(content=result)

    except Exception as e:
        logger.error(f"Pipeline Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Inference Failed: {str(e)}")

    finally:
        # Clean up the original uploaded file to save disk space
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == "__main__":
    import uvicorn
    # Start the server
    uvicorn.run(app, host="0.0.0.0", port=8000)