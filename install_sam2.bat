@echo off
echo ============================================
echo  Installing SAM2 for Railway Monitor
echo ============================================
echo.

echo Step 1: Installing SAM2 package...
pip install git+https://github.com/facebookresearch/sam2.git

echo.
echo Step 2: Creating models/sam2 directory...
if not exist "models\sam2" mkdir models\sam2

echo.
echo Step 3: Downloading SAM2-tiny checkpoint (~160MB, fastest)...
python -c "from src.sam2_engine import SAM2Segmentor; s = SAM2Segmentor(model_size='tiny')"

echo.
echo ============================================
echo  SAM2 installation complete!
echo  Restart server.py and reprocess your videos
echo  to get pixel-level segmentation masks.
echo ============================================
pause
