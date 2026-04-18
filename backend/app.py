import io
import os
import numpy as np
import pandas as pd
import cv2

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from ultralytics import YOLO
from skimage.measure import label, regionprops

import joblib
import warnings
warnings.filterwarnings("ignore")

app = FastAPI()

# =========================
# CORS
# =========================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# LOAD MODELS
# =========================
print("🚀 Loading YOLO...")
model_det = YOLO("best_new.pt")

print("📊 Loading CSVs...")
calib_df = pd.read_csv("calibration.csv")

nutrition_df = pd.read_csv("nutrition.csv")
nutrition_df["food"] = nutrition_df["food"].str.lower().str.strip()
calorie_dict = dict(zip(nutrition_df["food"], nutrition_df["kcal_per_100g"]))

count_df = pd.read_csv("count_based_config.csv")
count_df["food"] = count_df["food"].str.lower().str.strip()
count_weight_dict = dict(zip(count_df["food"], count_df["weight_per_item"]))

# =========================
# LOAD ML MODELS
# =========================
print("🤖 Loading ML models...")

model_dir = "models"

xgb_models = {}
rf_models = {}
cols_models = {}

for file in os.listdir(model_dir):
    path = os.path.join(model_dir, file)

    if file.startswith("xgb_"):
        key = file.replace("xgb_", "").replace(".pkl", "")
        xgb_models[key] = joblib.load(path)

    elif file.startswith("rf_"):
        key = file.replace("rf_", "").replace(".pkl", "")
        rf_models[key] = joblib.load(path)

    elif file.startswith("cols_"):
        key = file.replace("cols_", "").replace(".pkl", "")
        cols_models[key] = joblib.load(path)

print("✅ Models Loaded:", list(rf_models.keys()))

# =========================
# ROOT
# =========================
@app.get("/")
def home():
    return {"status": "API Running 🚀"}

# =========================
# PREDICT
# =========================
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # ✅ FIXED IMAGE READING (CRITICAL)
    file_bytes = await file.read()
    np_arr = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    results = model_det(image, conf=0.25)

    total_calories = 0
    rows = []
    count_items = {}
    count = 1

    for r in results:
        if r.masks is None:
            continue

        masks = r.masks.data.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy()
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()

        for i in range(len(masks)):

            mask = (masks[i] > 0.5).astype(np.uint8)

            y_idx, x_idx = np.where(mask)
            if len(x_idx) == 0:
                continue

            x_min, x_max = x_idx.min(), x_idx.max()
            y_min, y_max = y_idx.min(), y_idx.max()
            mask = mask[y_min:y_max+1, x_min:x_max+1]

            mask_area = np.sum(mask)
            height, width = mask.shape
            bbox_area = width * height

            labeled = label(mask)
            regions = regionprops(labeled)
            if len(regions) == 0:
                continue

            region = max(regions, key=lambda r: r.area)

            perimeter = region.perimeter
            convex_area = region.area_convex
            major_axis = region.axis_major_length
            minor_axis = region.axis_minor_length

            food = model_det.names[int(classes[i])].lower().strip()
            conf = float(confs[i])

            # =========================
            # COUNT BASED ITEMS
            # =========================
            if food in count_weight_dict:
                count_items[food] = count_items.get(food, 0) + 1
                continue

            # =========================
            # REGRESSION
            # =========================
            if food not in xgb_models or food not in rf_models or food not in cols_models:
                continue

            xgb = xgb_models[food]
            rf = rf_models[food]
            cols = cols_models[food]

            # ===== FEATURE EXTRACTION =====
            area_ratio = mask_area / (bbox_area + 1e-6)
            aspect_ratio = width / (height + 1e-6)
            solidity = mask_area / (convex_area + 1e-6)
            eccentricity = region.eccentricity

            equiv_diameter = np.sqrt(4 * mask_area / np.pi)
            thickness = mask_area / (bbox_area + 1e-6)
            volume_proxy = (equiv_diameter ** 2) * thickness

            roundness = (4 * np.pi * mask_area) / (perimeter**2 + 1e-6)
            compactness = (perimeter**2) / (mask_area + 1e-6)

            elongation = major_axis / (minor_axis + 1e-6)
            fill_ratio = mask_area / (convex_area + 1e-6)

            features = pd.DataFrame([{
                "area_ratio": area_ratio,
                "aspect_ratio": aspect_ratio,
                "solidity": solidity,
                "eccentricity": eccentricity,
                "equiv_diameter": equiv_diameter,
                "thickness": thickness,
                "volume_proxy": volume_proxy,
                "roundness": roundness,
                "compactness": compactness,
                "elongation": elongation,
                "fill_ratio": fill_ratio
            }])[cols]

            pred_xgb = np.exp(xgb.predict(features)[0]) - 1
            pred_rf = np.exp(rf.predict(features)[0]) - 1
            pred = 0.5 * pred_xgb + 0.5 * pred_rf

            # ===== CALIBRATION =====
            row = calib_df[calib_df["food"] == food]
            if len(row) > 0:
                pred = row["a"].values[0] * pred + row["b"].values[0]

            kcal = (pred / 100) * calorie_dict.get(food, 0)

            total_calories += kcal

            rows.append({
                "id": count,
                "food": food,
                "confidence": round(conf, 2),
                "weight": round(pred, 2),
                "calories": round(kcal, 2)
            })

            count += 1

    # =========================
    # FINAL COUNT-BASED ITEMS
    # =========================
    for food, cnt in count_items.items():
        weight_per_item = count_weight_dict[food]
        total_weight = cnt * weight_per_item

        kcal = (total_weight / 100) * calorie_dict.get(food, 0)

        total_calories += kcal

        rows.append({
            "id": count,
            "food": f"{food} x {cnt}",
            "confidence": None,
            "weight": round(total_weight, 2),
            "calories": round(kcal, 2)
        })

        count += 1

    return {
        "items": rows,
        "total_calories": round(total_calories, 2)
    }