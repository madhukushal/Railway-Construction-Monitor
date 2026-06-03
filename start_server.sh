#!/bin/bash
echo "================================================"
echo "  Railway Construction Monitor — Backend Server"
echo "================================================"
echo ""
echo "Installing / verifying dependencies..."
pip install -r requirements_server.txt
echo ""
echo "Starting Grounding DINO server at http://localhost:8000"
echo "First run downloads ~700MB model — please wait..."
echo ""
python server.py
