from flask import Flask, render_template, request, jsonify
import os
from werkzeug.utils import secure_filename
import pdfplumber
import re
import pandas as pd
from datetime import datetime
import numpy as np
from math import exp
from pheno import calculate_phenoage
import joblib
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create uploads folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Create results folder if it doesn't exist
os.makedirs('results', exist_ok=True)

# Load CKD Model
try:
    ckd_model = joblib.load("best_ckd_model.pkl")
    CKD_MODEL_LOADED = True
except Exception as e:
    print(f"Warning: CKD model not loaded - {str(e)}")
    CKD_MODEL_LOADED = False

try:
    liver_model = joblib.load("best_liver_model.pkl")
    LIVER_MODEL_LOADED = True
except Exception as e:
    print(f"Warning: Liver model not loaded - {str(e)}")
    LIVER_MODEL_LOADED = False

# CKD Biomarker Feature Order (must match training)
ckd_biomarkers = [
    'age', 'blood_pressure', 'specific_gravity', 'albumin', 'sugar',
    'red_blood_cells', 'pus_cell', 'pus_cell_clumps', 'bacteria', 'blood_glucose_random',
    'blood_urea', 'serum_creatinine', 'sodium', 'haemoglobin', 'packed_cell_volume',
    'white_blood_cell_count', 'red_blood_cell_count', 'hypertension', 'diabetes_mellitus',
    'coronary_artery_disease', 'appetite', 'peda_edema', 'aanemia'
]

liver_biomarkers = [
    'Age of the patient',
    'Gender of the patient',
    'Total Bilirubin',
    'Direct Bilirubin',
    '\xa0Alkphos Alkaline Phosphotase',  # Note: leading non-breaking space
    '\xa0Sgpt Alamine Aminotransferase',  # Note: leading non-breaking space
    'Sgot Aspartate Aminotransferase',
    'Total Protiens',
    '\xa0ALB Albumin',  # Note: leading non-breaking space
    'A/G Ratio Albumin and Globulin Ratio'
]

# Biomarker mappings from scan3.py
biomarker_mapping = {
    "Albumin": [r"albumin", r"serum albumin", r"alb\.?"],
    "Alkaline Phosphatase": [r"alkaline phosphatase", r"alk\.? phos\.?", r"alp", r"alkphos"],
    "Creatinine": [r"creatinine", r"serum creatinine", r"creat\.?"],
    "Glucose": [
        r"glucose", r"blood glucose", r"fasting glucose", r"plasma glucose", r"fbs", r"fbg",
        r"fasting(?:\s+blood)?\s+(?:sugar|glucose)[^\d]*?([\d.]+)",
        r"(?:blood\s+)?glucose[\s-]*fasting[^\d]*?([\d.]+)",
        r"f(?:asting)?\.?\s*b(?:lood)?\.?\s*s(?:ugar)?\.?\s*[^\d]*?([\d.]+)",
        r"fbs[^\d]*?([\d.]+)",
        r"fbg[^\d]*?([\d.]+)"
    ],
    "CRP": [
        r"c[\s-]*reactive\s*protein\s*\(?crp\)?[^\d\n]*?([\d.]+)",
        r"crp[^\d\n]*?([\d.]+)",
        r"c[\s-]*reactive\s*protein[^\d\n]*?([\d.]+)",
        r"hs[\s-]*crp[^\d\n]*?([\d.]+)",
        r"high\s*sensitivity\s*crp[^\d\n]*?([\d.]+)",
        r"hscrp[^\d\n]*?([\d.]+)",
        r"c[\s-]*reactive\s*protein\s*\(crp\)\s*-*\s*quantitative[^\d\n]*?([\d.]+)"
    ],
    "Lymphocyte": [r"lymphocytes", r"lymphocyte percentage", r"lymph[^\w]?%", r"lymph", r"lymphocyte", r"lymphs"],
    "MCV": [r"mcv", r"mean corpuscular volume", r"mean cell volume"],
    "RDW": [r"rdw", r"red cell distribution width", r"rdw[^\w]?cv", r"rdw[^\w]?sd", r"red cell distribution"],
    "WBC": [r"wbc", r"white blood cells", r"white blood cell count", r"leukocytes", r"tlc", r"white cell count", r"leukocyte"],
    "Age": [
        r"age[^\d\n]*?(\d+)",
        r"age\s*:\s*(\d+)",
        r"patient\s*age\s*[:\s]\s*(\d+)",
        r"dob.*?(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})",  # Date of birth pattern
        r"date\s+of\s+birth.*?(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})"  # Alternative DOB pattern
    ],
    # CKD-specific biomarkers
    "Blood Pressure": [r"blood\s*pressure[^\d]*?([\d]+)[/\s]*([\d]+)", r"bp[^a-z][^\d]*?([\d]+)[/\s]*([\d]+)", r"systolic[^\d]*?([\d]+)"],
    "Specific Gravity": [r"specific\s*gravity[^\d]*?([\d.]+)", r"sp\.?\s*gr\.?[^\d]*?([\d.]+)", r"urine\s*sg[^\d]*?([\d.]+)"],
    "Urine Sugar": [
        r"sugar\s*\(?urine\)?[^\n]*?(negative|nil|trace|\+1|\+2|\+3|\+4|[\d.]+)",
        r"urine\s*sugar[^\n]*?(negative|nil|trace|\+1|\+2|\+3|\+4|[\d.]+)",
        r"glucose[^\n]*?(negative|nil|trace|\+1|\+2|\+3|\+4)"
    ],
    "Urine RBC": [
        r"rbcs?[^\n]*?([\d]+(?:-[\d]+)?)",
        r"red\s*blood\s*cells?[^\n]*?([\d]+(?:-[\d]+)?)",
        r"rbc[^\n]*?(nil|negative|[\d]+(?:-[\d]+)?)"
    ],
    "Pus Cells": [
        r"pus\s*cells?[^\n]*?([\d]+(?:-[\d]+)?)",
        r"wbc\s*\(?urine\)?[^\n]*?([\d]+(?:-[\d]+)?)",
        r"pus\s*cell[^\n]*?(nil|negative|[\d]+(?:-[\d]+)?)"
    ],
    "Pus Cell Clumps": [
        r"pus\s*cell\s*clumps?[^\n]*?(present|absent|yes|no|seen|not\s*seen|nil)",
        r"clumps[^\n]*?(present|absent|yes|no|seen|not\s*seen|nil)",
        r"pcc[^\n]*?(present|absent|yes|no|seen|not\s*seen|nil)"
    ],
    "Bacteria": [r"bacteria[^\n]*?(present|absent|yes|no|positive|negative|seen|not\s*seen)"],
    "Blood Urea": [r"blood\s*urea[^\d]*?([\d.]+)", r"urea[^\d]*?([\d.]+)", r"bun[^\d]*?([\d.]+)"],
    "Sodium": [r"sodium[^\d]*?([\d.]+)", r"na\+?[^\d]*?([\d.]+)", r"serum\s*sodium[^\d]*?([\d.]+)"],
    "Hemoglobin": [r"hemoglobin[^\d]*?([\d.]+)", r"hb[^a-z][^\d]*?([\d.]+)", r"haemoglobin[^\d]*?([\d.]+)", r"hgb[^\d]*?([\d.]+)"],
    "PCV": [r"packed\s*cell\s*volume[^\d]*?([\d.]+)", r"pcv[^a-z][^\d]*?([\d.]+)", r"hematocrit[^\d]*?([\d.]+)", r"haematocrit[^\d]*?([\d.]+)", r"hct[^\d]*?([\d.]+)"],
    "RBC Count": [r"red\s*blood\s*cell\s*count[^\d]*?([\d.]+)", r"rbc\s*count[^\d]*?([\d.]+)", r"total\s*rbc[^\d]*?([\d.]+)", r"erythrocyte\s*count[^\d]*?([\d.]+)"]
}

biomarker_mapping.update({
    # Liver-specific biomarkers
    "Total Bilirubin": [
        r"total\s*bilirubin[^\d]*?([\d.]+)",
        r"bilirubin\s*\(?total\)?[^\d]*?([\d.]+)",
        r"bilirubin\s*total[^\d]*?([\d.]+)",
        r"t\.?\s*bilirubin[^\d]*?([\d.]+)",
        r"t\s+bilirubin[^\d]*?([\d.]+)",
        r"t\.?b\.?i\.?l\.?[^\d]*?([\d.]+)",
        r"tbil[^\d]*?([\d.]+)",
        r"t-bil[^\d]*?([\d.]+)",
        r"total\s*bil[^\d]*?([\d.]+)",
        r"bilirubin\s*:\s*([\d.]+)",  # Simple format "Bilirubin: 0.88"
        r"bilirubin[^\d\n]*?total[^\d]*?([\d.]+)",  # "Bilirubin Total: 0.88" format
        r"^[^\n]*bilirubin[^\d]*?([\d.]+)(?!.*direct)",  # Line with bilirubin but not direct (multiline)
    ],
    "Direct Bilirubin": [
        r"direct\s*bilirubin[^\d]*?([\d.]+)",
        r"bilirubin\s*direct[^\d]*?([\d.]+)",
        r"bilirubin\s*\(direct\)[^\d]*?([\d.]+)",
        r"d\.?\s*bilirubin[^\d]*?([\d.]+)",
        r"d\s+bilirubin[^\d]*?([\d.]+)",
        r"d\.?b\.?i\.?l\.?[^\d]*?([\d.]+)",
        r"dbil[^\d]*?([\d.]+)",
        r"d-bil[^\d]*?([\d.]+)",
        r"conjugated\s*bilirubin[^\d]*?([\d.]+)",
        r"direct\s*bil[^\d]*?([\d.]+)",
        r"bilirubin[^\d\n]*?direct[^\d]*?([\d.]+)",  # "Bilirubin Direct: 0.24" format
    ],
    "Alkphos Alkaline Phosphotase": [
        r"alkphos[^\d]*?([\d.]+)",
        r"alkaline\s*phosphatase[^\d]*?([\d.]+)",
        r"alp[^\d]*?([\d.]+)",
        r"alk\s*phos[^\d]*?([\d.]+)"
    ],
    "Sgpt Alamine Aminotransferase": [
        r"sgpt[^\d]*?([\d.]+)",
        r"alanine\s+aminotransferase[^\d]*?([\d.]+)",
        r"alt[^\d]*?([\d.]+)",
        r"s\.?g\.?p\.?t\.?[^\d]*?([\d.]+)"
    ],
    "Sgot Aspartate Aminotransferase": [
        r"sgot[^\d]*?([\d.]+)",
        r"aspartate\s+aminotransferase[^\d]*?([\d.]+)",
        r"ast[^\d]*?([\d.]+)",
        r"s\.?g\.?o\.?t\.?[^\d]*?([\d.]+)"
    ],
    "Total Protiens": [
        r"total\s*proteins?[^\d]*?([\d.]+)",
        r"total\s*protiens?[^\d]*?([\d.]+)"
    ],
    "ALB Albumin": [
        r"alb\s*albumin[^\d]*?([\d.]+)",
        r"albumin\s*\(?serum\)?[^\d]*?([\d.]+)",
        r"serum\s*albumin[^\d]*?([\d.]+)",
        r"alb\s*:\s*([\d.]+)",
        r"albumin\s*:\s*([\d.]+)",
        r"(?:lft|liver|hepatic).*?albumin[^\d]*?([\d.]+)",  # In liver function test context
        r"albumin[^\d]*?([\d.]+)"  # General albumin match (will be checked after other biomarkers)
    ],
    "A/G Ratio Albumin and Globulin Ratio": [
        r"a/?g\s*ratio[^\d]*?([\d.]+)",
        r"albumin\s*and\s*globulin\s*ratio[^\d]*?([\d.]+)",
        r"albumin\s*/\s*globulin[^\d]*?([\d.]+)"
    ],
    "Gender of the patient": [
        r"gender\s*of\s*the\s*patient[^\n]*?(male|female)",
        r"sex[^\n]*?(male|female)",
        r"gender[^\n]*?:\s*(male|female)",
        r"sex[^\n]*?:\s*(male|female)",
        r"patient\s*sex[^\n]*?(male|female)",
        r"patient\s*gender[^\n]*?(male|female)",
        r"gender[^\n]{0,30}(male|female)",
        r"sex[^\n]{0,30}(male|female)",
        r"\b(male|female)\b",  # Standalone male/female words
    ]
})

# Define typical ranges for validation
biomarker_ranges = {
    "Albumin": (2.0, 6.0),  # g/dL
    "Alkaline Phosphatase": (20, 500),  # U/L
    "Creatinine": (0.2, 15.0),  # mg/dL
    "Glucose": (30, 500),  # mg/dL (wide range to include both mg/dL and mmol/L)
    "CRP": (0, 100),  # mg/L
    "Lymphocyte": (0, 100),  # %
    "MCV": (60, 120),  # fL
    "RDW": (10, 25),  # %
    "WBC": (1.0, 30.0),  # 10^3/μL
    # CKD biomarker ranges
    "Blood Pressure": (60, 250),  # mm/Hg (systolic)
    "Specific Gravity": (1.000, 1.040),
    "Urine Sugar": (0, 5),  # 0-5+ scale (not binary)
    "Urine RBC": (0, 50),  # cells/hpf (numeric, not binary)
    "Pus Cells": (0, 100),  # cells/hpf (numeric, not binary)
    "Blood Urea": (5, 150),  # mg/dL
    "Sodium": (120, 160),  # mEq/L
    "Hemoglobin": (5, 20),  # g/dL
    "PCV": (20, 60),  # %
    "RBC Count": (2.0, 8.0),  # million/μL
    # Liver biomarker ranges
    "Total Bilirubin": (0.1, 30.0),  # mg/dL
    "Direct Bilirubin": (0.0, 15.0),  # mg/dL
    "Alkphos Alkaline Phosphotase": (20, 500),  # U/L
    "Sgpt Alamine Aminotransferase": (5, 500),  # U/L
    "Sgot Aspartate Aminotransferase": (5, 500),  # U/L
    "Total Protiens": (4.0, 10.0),  # g/dL
    "ALB Albumin": (2.0, 6.0),  # g/dL
    "A/G Ratio Albumin and Globulin Ratio": (0.5, 3.0)  # ratio
}

# Define unit conversion factors
unit_conversion = {
    "Glucose": {
        "mmol/l": 18.0182,  # Convert mmol/L to mg/dL (multiply)
        "mmol/L": 18.0182,
        "mg/dl": 1.0,       # No conversion needed
        "mg/dL": 1.0
    },
    "Creatinine": {
        "μmol/l": 0.0113,   # Convert μmol/L to mg/dL
        "μmol/L": 0.0113,
        "umol/l": 0.0113,
        "umol/L": 0.0113,
        "mg/dl": 1.0,       # No conversion needed
        "mg/dL": 1.0
    }
}

# PhenoAge coefficients and intercepts
PHENOAGE_COEFFICIENTS = {
    'Albumin': -0.0336,
    'Creatinine': 0.0095,
    'Glucose': 0.1953,
    'CRP': 0.0954,
    'Lymphocyte': -0.0120,
    'MCV': 0.0268,
    'RDW': 0.3306,
    'WBC': 0.0554,
    'Alkaline Phosphatase': 0.0268
}

PHENOAGE_INTERCEPT = -19.907

# CKD biomarker mappings for extraction from PDF
ckd_biomarker_mapping = {
    "bp": [r"blood\s*pressure", r"bp[^a-z]", r"systolic"],
    "sg": [r"specific\s*gravity", r"sp\.?\s*gr\.?", r"sg[^a-z]"],
    "al": [
        r"albumin\s*\(urine\)",
        r"urine\s*albumin",
        r"serum\s*albumin",
        r"albumin\s*\(serum\)",
        r"blood\s*albumin",
        r"albumin\s*\(blood\)",
        r"albumin\s*of\s*(?:blood|serum)",
        r"plasma\s*albumin"
    ],
    "su": [r"sugar\s*\(urine\)", r"urine\s*sugar", r"urine\s*glucose"],
    "rbc": [r"red\s*blood\s*cells?\s*\(urine\)", r"rbc\s*\(urine\)"],
    "pc": [r"pus\s*cells?", r"wbc\s*\(urine\)"],
    "pcc": [r"pus\s*cell\s*clumps?"],
    "ba": [r"bacteria"],
    "bgr": [r"blood\s*glucose\s*random", r"random\s*blood\s*sugar", r"rbs"],
    "bu": [r"blood\s*urea", r"urea"],
    "sc": [r"serum\s*creatinine", r"creatinine"],
    "sod": [r"sodium", r"na\+?"],
    "hemo": [r"hemoglobin", r"hb[^a-z]", r"haemoglobin"],
    "pcv": [r"packed\s*cell\s*volume", r"pcv", r"hematocrit", r"haematocrit"],
    "wc": [r"white\s*blood\s*cell\s*count", r"wbc\s*count", r"total\s*leukocyte"],
    "rc": [r"red\s*blood\s*cell\s*count", r"rbc\s*count", r"total\s*rbc"],
    "htn": [r"hypertension", r"htn"],
    "dm": [r"diabetes\s*mellitus", r"diabetes", r"dm[^a-z]"],
    "cad": [r"coronary\s*artery\s*disease", r"cad[^a-z]"],
    "appet": [r"appetite"],
    "pe": [r"pedal\s*edema", r"pedal\s*oedema"],
    "ane": [r"anemia", r"anaemia"]
}

def extract_text_from_pdf(pdf_path):
    """Extract text from PDF using pdfplumber"""
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text

def normalize_wbc_for_model(value):
    """Ensure white blood cell counts are represented as K/µL for the CKD model."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    if numeric == 0:
        return 0.0
    return numeric if numeric >= 50 else numeric * 1000

def normalize_urine_rbc_for_model(value):
    """Normalize urine RBC counts to binary presence/absence for the CKD model."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    return 1.0 if numeric > 0 else 0.0

def normalize_gender_for_model(value):
    """Convert gender strings to model-friendly numeric values (Male=1, Female=0).
    
    Model expects:
    - 0 = Female
    - 1 = Male
    """
    if value is None:
        return 0.0  # Default to Female if not specified
    if isinstance(value, str):
        value = value.strip().lower()
        if 'male' in value:
            return 1.0
        if 'female' in value:
            return 0.0
        # If string doesn't contain male/female, default to 0
        return 0.0
    try:
        # If it's already a number, ensure it's 0 or 1
        num_value = float(value)
        if num_value == 1.0:
            return 1.0  # Male
        else:
            return 0.0  # Female (default for any other value)
    except (TypeError, ValueError):
        return 0.0  # Default to Female on error

def extract_age_from_dob(dob_str):
    """Extract age from date of birth string"""
    try:
        # Try different date formats
        for fmt in ['%d/%m/%Y', '%d-%m-%Y', '%m/%d/%Y', '%m-%d-%Y', '%d/%m/%y', '%d-%m-%y']:
            try:
                dob = datetime.strptime(dob_str, fmt)
                today = datetime.now()
                age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
                if 0 <= age <= 120:  # Reasonable age range
                    return age
            except ValueError:
                continue
    except Exception:
        pass
    return None

def extract_values(pdf_path):
    """Extract biomarker values from PDF with improved accuracy"""
    try:
        # Extract text from PDF
        text = extract_text_from_pdf(pdf_path)
        
        # Debug: Show bilirubin-related text snippets
        bilirubin_matches = re.finditer(r'(?i)bilirubin[^\n]{0,50}', text)
        bilirubin_snippets = [match.group() for match in bilirubin_matches]
        if bilirubin_snippets:
            print("\n=== Bilirubin Text Snippets from PDF ===")
            for snippet in bilirubin_snippets[:5]:  # Show first 5 matches
                print(f"  '{snippet.strip()}'")
            print("========================================\n")
        
        # Debug: Show gender-related text snippets
        gender_matches = re.finditer(r'(?i)(?:gender|sex|male|female)[^\n]{0,50}', text)
        gender_snippets = [match.group() for match in gender_matches]
        if gender_snippets:
            print("\n=== Gender Text Snippets from PDF ===")
            for snippet in gender_snippets[:10]:  # Show first 10 matches
                print(f"  '{snippet.strip()}'")
            print("=====================================\n")
        
        # Initialize results
        results = {
            'biomarker_values': {},
            'units': {},
            'phenoage': None,
            'chronological_age': None
        }
        
        # Parse biomarkers with improved pattern matching
        for biomarker, patterns in biomarker_mapping.items():
            for pattern in patterns:
                try:
                    if biomarker == "Age":
                        match = re.search(fr'(?i){pattern}', text)
                        if match:
                            age_str = match.group(1)
                            if '/' in age_str or '-' in age_str:  # It's a date
                                age = extract_age_from_dob(age_str)
                            else:
                                age = int(age_str)
                            if age and 0 <= age <= 120:  # Reasonable age range
                                results['chronological_age'] = age
                                break
                    else:
                        # Special handling for Urine Sugar and Urine Albumin - extract numeric values or convert text to scale
                        if biomarker in ["Urine Sugar", "Urine Albumin"]:
                            match = re.search(fr'(?i){pattern}', text.lower())
                            if match:
                                text_value = match.group(1).lower()
                                # Convert to scale: negative/nil/normal=0, trace=1, +1=2, +2=3, +3=4, +4=5
                                if 'negative' in text_value or 'nil' in text_value or 'normal' in text_value:
                                    value = 0
                                elif 'trace' in text_value:
                                    value = 1
                                elif '+4' in text_value or '4+' in text_value:
                                    value = 5
                                elif '+3' in text_value or '3+' in text_value:
                                    value = 4
                                elif '+2' in text_value or '2+' in text_value:
                                    value = 3
                                elif '+1' in text_value or '1+' in text_value:
                                    value = 2
                                elif 'positive' in text_value or '+' in text_value:
                                    value = 2  # Default positive
                                else:
                                    try:
                                        # Try to extract numeric value
                                        value = float(text_value)
                                    except ValueError:
                                        continue
                                results['biomarker_values'][biomarker] = value
                                results['units'][biomarker] = ''
                                break
                        # Special handling for Urine RBC and Pus Cells - extract numeric values
                        elif biomarker in ["Urine RBC", "Pus Cells"]:
                            match = re.search(fr'(?i){pattern}', text.lower())
                            if match:
                                text_value = match.group(1).lower()
                                # Try to extract numeric value
                                if 'nil' in text_value or 'negative' in text_value or 'normal' in text_value:
                                    value = 0
                                else:
                                    try:
                                        if '-' in text_value and text_value[0].isdigit():
                                            # Range like "3-5" - take the average
                                            parts = text_value.split('-')
                                            value = (float(parts[0]) + float(parts[1])) / 2
                                        else:
                                            value = float(text_value)
                                    except ValueError:
                                        # If can't parse as number, skip
                                        continue
                                if biomarker == "Urine RBC":
                                    value = normalize_urine_rbc_for_model(value)
                                results['biomarker_values'][biomarker] = value
                                results['units'][biomarker] = ''
                                break
                        # Special handling for Gender - extract as text string
                        elif biomarker == "Gender of the patient":
                            match = re.search(fr'(?i){pattern}', text.lower())
                            if match:
                                gender_text = match.group(1).lower()
                                # Store as text string (will be converted to numeric in predict_liver)
                                results['biomarker_values'][biomarker] = gender_text
                                results['units'][biomarker] = ''
                                print(f"✓ Extracted {biomarker}: {gender_text}")
                                break
                        # Special handling for text-based biomarkers (Pus Cell Clumps, Bacteria)
                        elif biomarker in ["Pus Cell Clumps", "Bacteria"]:
                            match = re.search(fr'(?i){pattern}', text.lower())
                            if match:
                                text_value = match.group(1).lower()
                                # Convert text to numeric (1 for present/yes/positive, 0 for absent/no/negative/nil)
                                if 'present' in text_value or 'yes' in text_value or 'positive' in text_value or 'seen' in text_value:
                                    value = 1
                                elif 'absent' in text_value or 'no' in text_value or 'negative' in text_value or 'not' in text_value or 'nil' in text_value:
                                    value = 0
                                else:
                                    continue  # Skip if can't determine
                                results['biomarker_values'][biomarker] = value
                                results['units'][biomarker] = ''
                                break
                        # For glucose, use the pattern as is since we included capture group
                        elif biomarker == "Glucose":
                            match = re.search(fr'(?i){pattern}', text.lower())
                            if match:
                                value = float(match.group(1))
                                unit = 'mg/dL'  # Default unit for glucose
                        # Special handling for Blood Pressure (extracts systolic only)
                        elif biomarker == "Blood Pressure":
                            match = re.search(fr'(?i){pattern}', text.lower())
                            if match:
                                value = float(match.group(1))  # Get systolic value
                                unit = 'mm/Hg'
                        else:
                            # For other biomarkers, use the standard pattern with improved boundary detection
                            value_pattern = fr'(?i){pattern}[^\d]*?([\d.]+)(?:\s*([a-zA-Z/%]+))?'
                            match = re.search(value_pattern, text.lower())
                            if match:
                                value = float(match.group(1))
                                unit = match.group(2) if len(match.groups()) > 1 and match.group(2) else ''
                        
                        if match and biomarker not in ["Pus Cell Clumps", "Bacteria"]:
                            # Convert units if necessary
                            if biomarker in unit_conversion and unit.lower() in unit_conversion[biomarker]:
                                value *= unit_conversion[biomarker][unit.lower()]
                                unit = 'mg/dL'  # Standardize unit after conversion
                            
                            # Validate the value using ranges
                            if biomarker in biomarker_ranges:
                                min_val, max_val = biomarker_ranges[biomarker]
                                if min_val <= value <= max_val:
                                    results['biomarker_values'][biomarker] = value
                                    results['units'][biomarker] = unit
                                    print(f"✓ Extracted {biomarker}: {value} {unit}")
                                    break
                                else:
                                    print(f"✗ {biomarker} value {value} out of range [{min_val}, {max_val}]")
                            else:
                                # No range validation, just add it
                                results['biomarker_values'][biomarker] = value
                                results['units'][biomarker] = unit
                                print(f"✓ Extracted {biomarker}: {value} {unit} (no range validation)")
                                break
                except (ValueError, IndexError) as e:
                    # Skip this pattern if there's an error in extraction
                    continue
        
        # Calculate PhenoAge if enough biomarkers and age are available
        required_biomarkers = {
            'Albumin', 'Creatinine', 'Glucose', 'CRP', 'Lymphocyte',
            'MCV', 'RDW', 'Alkaline Phosphatase', 'WBC'
        }
        
        # Debug: Print extracted biomarkers
        print("\n=== Extracted Biomarkers ===")
        for marker, value in results['biomarker_values'].items():
            print(f"{marker}: {value}")
        print("==========================\n")
        
        # Debug: Print liver-specific biomarkers
        liver_biomarker_names = [
            'Total Bilirubin', 'Direct Bilirubin', 'Alkphos Alkaline Phosphotase',
            'Sgpt Alamine Aminotransferase', 'Sgot Aspartate Aminotransferase',
            'Total Protiens', 'ALB Albumin', 'A/G Ratio Albumin and Globulin Ratio'
        ]
        print("\n=== Liver Biomarkers Extraction Summary ===")
        for marker in liver_biomarker_names:
            if marker in results['biomarker_values']:
                print(f"✓ {marker}: {results['biomarker_values'][marker]}")
            else:
                print(f"✗ {marker}: NOT FOUND")
        print("==========================================\n")
        
        # Debug: Check gender extraction
        if 'Gender of the patient' in results['biomarker_values']:
            gender_extracted = results['biomarker_values']['Gender of the patient']
            print(f"=== Gender Extraction ===")
            print(f"Extracted gender value: '{gender_extracted}' (type: {type(gender_extracted).__name__})")
            print(f"=========================\n")
        else:
            print(f"=== Gender Extraction ===")
            print(f"WARNING: Gender not extracted from PDF")
            print(f"=========================\n")
        
        available_biomarkers = set(results['biomarker_values'].keys())
        if required_biomarkers.issubset(available_biomarkers) and results['chronological_age'] is not None:
            try:
                phenoage = calculate_phenoage(
                    age=results['chronological_age'],
                    albumin=results['biomarker_values']['Albumin'],
                    creatinine=results['biomarker_values']['Creatinine'],
                    glucose=results['biomarker_values']['Glucose'],
                    crp=results['biomarker_values']['CRP'],
                    lymphocytes=results['biomarker_values']['Lymphocyte'],
                    mcv=results['biomarker_values']['MCV'],
                    rdw=results['biomarker_values']['RDW'],
                    alkaline_phosphatase=results['biomarker_values']['Alkaline Phosphatase'],
                    wbc=results['biomarker_values']['WBC']
                )
                results['phenoage'] = round(phenoage, 1)
                results['age_acceleration'] = round(phenoage - results['chronological_age'], 1)
            except Exception as e:
                print(f"Error calculating PhenoAge: {str(e)}")
        
        return results
    except Exception as e:
        raise Exception(f"Error extracting values: {str(e)}")

def predict_ckd(patient_data):
    """Predict CKD using the loaded model"""
    if not CKD_MODEL_LOADED:
        return {
            'error': 'CKD model not loaded',
            'prediction': None,
            'probability': None
        }
    
    try:
        # Map abbreviated keys to full feature names
        feature_mapping = {
            'age': 'age',
            'bp': 'blood_pressure',
            'sg': 'specific_gravity',
            'al': 'albumin',
            'su': 'sugar',
            'rbc': 'red_blood_cells',
            'pc': 'pus_cell',
            'pcc': 'pus_cell_clumps',
            'ba': 'bacteria',
            'bgr': 'blood_glucose_random',
            'bu': 'blood_urea',
            'sc': 'serum_creatinine',
            'sod': 'sodium',
            'hemo': 'haemoglobin',
            'pcv': 'packed_cell_volume',
            'wc': 'white_blood_cell_count',
            'rc': 'red_blood_cell_count',
            'htn': 'hypertension',
            'dm': 'diabetes_mellitus',
            'cad': 'coronary_artery_disease',
            'appet': 'appetite',
            'pe': 'peda_edema',
            'ane': 'aanemia'
        }
        
        # Convert patient data from abbreviated to full feature names
        mapped_data = {}
        for abbr_key, value in patient_data.items():
            full_key = feature_mapping.get(abbr_key, abbr_key)
            mapped_data[full_key] = value

        # Normalize white blood cell counts for the model (expecting K/µL)
        if 'white_blood_cell_count' in mapped_data:
            mapped_data['white_blood_cell_count'] = normalize_wbc_for_model(mapped_data['white_blood_cell_count'])

        if 'red_blood_cells' in mapped_data:
            mapped_data['red_blood_cells'] = normalize_urine_rbc_for_model(mapped_data['red_blood_cells'])

        # Ensure all required features are present in correct order
        patient_values = [mapped_data.get(biomarker, 0) for biomarker in ckd_biomarkers]
        
        # Debug: Print the feature names and values
        print("\n=== CKD Prediction Input ===")
        print("Feature names:", ckd_biomarkers)
        print("Feature values:", patient_values)
        print("===========================\n")
        
        # Convert to DataFrame
        input_df = pd.DataFrame([patient_values], columns=ckd_biomarkers)
        
        # Predict
        pred = ckd_model.predict(input_df)[0]
        prob = ckd_model.predict_proba(input_df)[0][1]
        
        return {
            'prediction': 'CKD Detected' if pred == 1 else 'No CKD',
            'probability': round(prob * 100, 2),
            'risk_level': 'High' if prob > 0.7 else 'Moderate' if prob > 0.4 else 'Low'
        }
    except Exception as e:
        return {
            'error': f'Error predicting CKD: {str(e)}',
            'prediction': None,
            'probability': None
        }

def predict_liver(patient_data):
    """Predict liver disease using the loaded liver model."""
    if not LIVER_MODEL_LOADED:
        return {
            'error': 'Liver model not loaded',
            'prediction': None,
            'probability': None
        }

    try:
        # Map extracted biomarker names to model feature names
        # The extracted names don't have the non-breaking space, but model expects them
        biomarker_name_mapping = {
            'Age of the patient': ['Age of the patient', 'chronological_age', 'age'],
            'Gender of the patient': ['Gender of the patient', 'gender', 'sex'],
            'Total Bilirubin': ['Total Bilirubin'],
            'Direct Bilirubin': ['Direct Bilirubin'],
            '\xa0Alkphos Alkaline Phosphotase': ['Alkphos Alkaline Phosphotase', '\xa0Alkphos Alkaline Phosphotase'],
            '\xa0Sgpt Alamine Aminotransferase': ['Sgpt Alamine Aminotransferase', '\xa0Sgpt Alamine Aminotransferase'],
            'Sgot Aspartate Aminotransferase': ['Sgot Aspartate Aminotransferase'],
            'Total Protiens': ['Total Protiens', 'Total Proteins'],
            '\xa0ALB Albumin': ['ALB Albumin', '\xa0ALB Albumin', 'Albumin'],  # Also check for general Albumin
            'A/G Ratio Albumin and Globulin Ratio': ['A/G Ratio Albumin and Globulin Ratio', 'A/G Ratio']
        }
        
        # Map values into the order expected by the liver model
        liver_values = []
        input_values_dict = {}  # Store values for debugging/display
        
        for biomarker in liver_biomarkers:
            # Get possible source names for this biomarker
            possible_names = biomarker_name_mapping.get(biomarker, [biomarker])
            
            # Try to find the value from any of the possible names
            value = None
            for name in possible_names:
                if name in patient_data:
                    value = patient_data[name]
                    break
            
            # Handle age mapping - could be in different keys
            if biomarker == 'Age of the patient':
                if value is None or value == 0:
                    value = patient_data.get('chronological_age', patient_data.get('age', 0))
                # Ensure age is numeric
                try:
                    value = float(value) if value else 0.0
                except (ValueError, TypeError):
                    value = 0.0
            elif biomarker == 'Gender of the patient':
                # Normalize gender first
                if value is None:
                    value = patient_data.get('gender', patient_data.get('sex', None))
                    if value is None:
                        # Gender not found - default to 0 (Female) but log it
                        print(f"  WARNING: Gender not found in patient data, defaulting to 0 (Female)")
                        value = 0.0
                value = normalize_gender_for_model(value)
                print(f"  Gender normalized: {value} ({'Male' if value == 1.0 else 'Female'})")
            else:
                # Ensure all other values are numeric (float)
                if value is None:
                    value = 0
                try:
                    value = float(value) if value else 0.0
                except (ValueError, TypeError):
                    value = 0.0
            
            liver_values.append(value)
            input_values_dict[biomarker] = value
            
            # Debug: Show which source was used
            if value != 0 or biomarker in ['Gender of the patient']:
                print(f"  {biomarker}: {value} (from: {[name for name in possible_names if name in patient_data] or 'default'})")

        # Debug: Print the feature names and values
        print("\n=== Liver Prediction Input ===")
        print("Feature names:", liver_biomarkers)
        print("Feature values:", liver_values)
        print("Input values dict:", input_values_dict)
        print("=============================\n")

        input_df = pd.DataFrame([liver_values], columns=liver_biomarkers)
        
        # Verify feature names match model expectations
        if hasattr(liver_model, 'feature_names_in_'):
            model_features = list(liver_model.feature_names_in_)
            print("\n=== Feature Name Verification ===")
            print("Model expects:", model_features)
            print("We are sending:", liver_biomarkers)
            print("Match:", model_features == liver_biomarkers)
            if model_features != liver_biomarkers:
                print("WARNING: Feature names don't match!")
                for i, (model_feat, our_feat) in enumerate(zip(model_features, liver_biomarkers)):
                    if model_feat != our_feat:
                        print(f"  Mismatch at index {i}: Model='{model_feat}' vs Ours='{our_feat}'")
                        print(f"    Model repr: {repr(model_feat)}")
                        print(f"    Ours repr: {repr(our_feat)}")
            print("================================\n")
        
        print("Input DataFrame shape:", input_df.shape)
        print("Input DataFrame columns:", list(input_df.columns))
        print("Input DataFrame dtypes:", input_df.dtypes)
        print("Input DataFrame:\n", input_df)

        try:
            pred = liver_model.predict(input_df)[0]
            print("Prediction result:", pred)
        except Exception as pred_error:
            print(f"Error during prediction: {str(pred_error)}")
            raise pred_error
        
        try:
            prob = liver_model.predict_proba(input_df)[0][1]
            print("Probability result:", prob)
        except Exception as prob_error:
            print(f"Error during probability calculation: {str(prob_error)}")
            raise prob_error

        return {
            'prediction': 'Liver Disease Detected' if pred == 1 else 'No Liver Disease',
            'probability': round(prob * 100, 2),
            'risk_level': 'High' if prob > 0.7 else 'Moderate' if prob > 0.4 else 'Low',
            'input_values': input_values_dict  # Include input values for frontend display
        }
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"Full error traceback:\n{error_trace}")
        return {
            'error': f'Error predicting liver disease: {str(e)}',
            'prediction': None,
            'probability': None
        }

def save_to_csv(values, units=None):
    """Save biomarker values and PhenoAge to CSV file"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_filename = f'results/biomarkers_{timestamp}.csv'
    
    # Create DataFrame with biomarkers and units
    data = []
    for marker, value in values.items():
        if marker not in ['phenoage', 'chronological_age', 'age_acceleration']:
            unit = units.get(marker, '') if units else ''
            data.append({
                'Biomarker': marker,
                'Value': value,
                'Unit': unit
            })
    
    df = pd.DataFrame(data)
    
    # Add ages if available
    if 'chronological_age' in values:
        df = pd.concat([df, pd.DataFrame([{
            'Biomarker': 'Chronological Age',
            'Value': values['chronological_age'],
            'Unit': 'years'
        }])], ignore_index=True)
    
    if 'phenoage' in values and values['phenoage'] is not None:
        df = pd.concat([df, pd.DataFrame([{
            'Biomarker': 'Biological Age (PhenoAge)',
            'Value': values['phenoage'],
            'Unit': 'years'
        }])], ignore_index=True)
        
        if 'age_acceleration' in values:
            df = pd.concat([df, pd.DataFrame([{
                'Biomarker': 'Age Acceleration',
                'Value': values['age_acceleration'],
                'Unit': 'years'
            }])], ignore_index=True)
    
    # Save to CSV
    df.to_csv(csv_filename, index=False)
    return csv_filename

@app.route('/')
def index():
    return render_template('bio.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and file.filename.endswith('.pdf'):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Extract values and calculate PhenoAge
            results = extract_values(filepath)
            
            # Ensure values are JSON serializable
            if results['phenoage'] is None:
                results['phenoage'] = "Not available (insufficient or invalid data)"
            if results['chronological_age'] is None:
                results['chronological_age'] = "Not found in report"
            if 'age_acceleration' in results and results['age_acceleration'] is None:
                results['age_acceleration'] = "Not available"
            
            # Save to CSV
            csv_filename = save_to_csv(results['biomarker_values'], results['units'])
            
            # Clean up the file
            os.remove(filepath)
            
            return jsonify({
                'success': True,
                'results': results,
                'csv_file': csv_filename
            })
        except Exception as e:
            # Clean up the file in case of error
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/save', methods=['POST'])
def save_values():
    """Handle manual updates to biomarker values"""
    try:
        values = request.json
        if not values:
            return jsonify({'error': 'No values provided'}), 400
        
        # Save updated values to CSV
        csv_filename = save_to_csv(values)
        
        return jsonify({
            'success': True,
            'csv_file': csv_filename
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_liver', methods=['POST'])
def liver_prediction():
    try:
        patient_data = request.json
        if not patient_data:
            return jsonify({'error': 'No patient data provided'}), 400

        result = predict_liver(patient_data)

        if 'error' in result:
            print(f"Liver prediction error: {result['error']}")
            return jsonify(result), 500

        return jsonify({
            'success': True,
            'liver_result': result
        })
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"Route handler error:\n{error_trace}")
        return jsonify({'error': str(e)}), 500

@app.route('/predict_ckd', methods=['POST'])
def ckd_prediction():
    """Handle CKD prediction requests"""
    try:
        patient_data = request.json
        if not patient_data:
            return jsonify({'error': 'No patient data provided'}), 400
        
        # Predict CKD
        result = predict_ckd(patient_data)
        
        if 'error' in result:
            return jsonify(result), 500
        
        return jsonify({
            'success': True,
            'ckd_result': result
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
