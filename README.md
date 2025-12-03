# Age Intelligence

A comprehensive medical biomarker analysis and disease prediction system that extracts clinical data from PDF reports and provides intelligent health insights including PhenoAge calculation and disease risk assessments.

## Features

- **PDF Biomarker Extraction**: Automatically extracts clinical biomarkers from medical PDF reports
- **PhenoAge Calculation**: Calculates biological age based on clinical biomarkers
- **Disease Prediction**: 
  - Chronic Kidney Disease (CKD) risk assessment
  - Liver disease prediction
- **Web Interface**: User-friendly Flask-based web application
- **Comprehensive Biomarker Support**: Handles 20+ clinical biomarkers including blood tests, urine analysis, and liver function tests

## Supported Biomarkers

### General Biomarkers
- Albumin, Creatinine, Glucose, CRP
- Lymphocyte, MCV, RDW, WBC
- Alkaline Phosphatase

### CKD-Specific Biomarkers
- Blood Pressure, Specific Gravity
- Urine Sugar, Urine RBC, Pus Cells
- Blood Urea, Sodium, Hemoglobin
- PCV, RBC Count, and more

### Liver Function Biomarkers
- Total/Direct Bilirubin
- Alkaline Phosphatase (ALP)
- SGPT (ALT), SGOT (AST)
- Total Proteins, Albumin
- A/G Ratio

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd "Age Intelligence/1"
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure the required model files are present:
- `best_ckd_model.pkl` - CKD prediction model
- `best_liver_model.pkl` - Liver disease prediction model

## Usage

### Web Application

1. Start the Flask application:
```bash
python app.py
```

2. Open your browser and navigate to `http://localhost:5000`

3. Upload a medical PDF report containing biomarker data

4. View the extracted results including:
   - Chronological vs PhenoAge comparison
   - CKD risk assessment
   - Liver disease prediction
   - Detailed biomarker analysis

### Command Line PhenoAge Calculation

```bash
python pheno.py
```

Follow the prompts to input biomarker values manually.

## Project Structure

```
Age Intelligence/1/
├── app.py                 # Main Flask application
├── pheno.py              # PhenoAge calculation module
├── requirements.txt      # Python dependencies
├── best_ckd_model.pkl   # CKD prediction model
├── best_liver_model.pkl  # Liver disease prediction model
├── templates/
│   └── bio.html          # Web interface template
├── uploads/              # Temporary file upload directory
├── results/              # Analysis results storage
├── kidney.ipynb          # CKD model development notebook
├── liver.ipynb           # Liver model development notebook
└── data files/           # Training datasets
```

## API Endpoints

- `GET /` - Main web interface
- `POST /upload` - Upload and analyze PDF reports
- `GET /results/<filename>` - View analysis results

## Model Information

### CKD Prediction Model
- **Features**: 24 clinical biomarkers
- **Algorithm**: Machine learning (details in model file)
- **Output**: Risk level (Low/Moderate/High) with probability

### Liver Disease Prediction Model  
- **Features**: 10 liver function biomarkers
- **Algorithm**: Machine learning (details in model file)
- **Output**: Disease prediction with confidence score

## PhenoAge Algorithm

The PhenoAge calculation uses clinical biomarkers to estimate biological age:
- **Input**: Chronological age + 9 biomarkers
- **Biomarkers**: Albumin, Creatinine, Glucose, CRP, Lymphocytes, MCV, RDW, Alkaline Phosphatase, WBC
- **Output**: Biological age with age acceleration/deceleration

## Dependencies

- **Flask** - Web framework
- **pdfplumber** - PDF text extraction
- **pandas** - Data manipulation
- **numpy** - Numerical computations
- **scikit-learn** - Machine learning utilities
- **joblib** - Model serialization
- **tensorflow** - Deep learning support
- **scipy** - Scientific computing

## File Upload Requirements

- **Format**: PDF files only
- **Size**: Maximum 16MB
- **Content**: Medical reports with biomarker values
- **Quality**: Clear, machine-readable text

## Error Handling

The system includes comprehensive error handling for:
- Missing or corrupted model files
- Invalid PDF formats
- Unreadable biomarker values
- Out-of-range measurements
- Missing required biomarkers

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is for educational and research purposes. Please ensure compliance with medical data regulations and patient privacy laws in your jurisdiction.

## Disclaimer

This tool is for informational purposes only and should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare providers for medical decisions.

## Support

For issues and questions:
- Check the model files are present in the root directory
- Verify PDF files contain readable text
- Ensure all dependencies are installed correctly
- Review the console output for detailed error messages
