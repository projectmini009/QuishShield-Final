\# QuishShield: An Explainable Context-Aware Framework for QR Code Phishing Detection



QuishShield is an academic mini-project that detects potential phishing threats in URLs and QR codes. It combines machine-learning-based URL analysis with QR decoding, OCR-based text analysis, and brand-domain consistency checks to provide explainable risk assessments.



The application is designed as a research and demonstration prototype. It does not guarantee that a URL is safe.



\## 1. Project Overview



QR codes are commonly used to share website links, but attackers can misuse them to direct users to phishing pages. QuishShield helps users examine suspicious URLs and QR-code images before visiting their destinations.



The application supports two input methods:



\- \*\*Direct URL analysis:\*\* Enter or paste a URL for machine-learning-based phishing detection.

\- \*\*QR-code analysis:\*\* Upload a QR-code image to decode its URL and analyze the decoded destination along with any readable surrounding text.



The system provides a risk category, risk score, analysis details, and explanations of the warning signals detected.



\## 2. Main Features



\- Direct URL scanning.

\- QR-code image upload and decoding using OpenCV.

\- URL feature extraction and machine-learning classification.

\- OCR-based text extraction using EasyOCR.

\- Social-engineering cue analysis.

\- Recognised brand-claim and destination-domain consistency checks.

\- Multi-signal explainable risk assessment.

\- Risk score and warning explanations.

\- Frontend and backend integration through Flask APIs.



\## 3. System Architecture



```text

&#x20;                USER INPUT

&#x20;                     |

&#x20;         +-----------+-----------+

&#x20;         |                       |

&#x20;     Direct URL              QR Image

&#x20;         |                       |

&#x20;         |                 OpenCV QR Decoding

&#x20;         |                       |

&#x20;         |                 Extracted URL

&#x20;         |                       |

&#x20;         |                 EasyOCR Text

&#x20;         |                       |

&#x20;         +-----------+-----------+

&#x20;                     |

&#x20;             URL Feature Extraction

&#x20;                     |

&#x20;            23-Feature ML Model

&#x20;                     |

&#x20;            URL Risk Assessment

&#x20;                     |

&#x20;         +-----------+-----------+

&#x20;         |                       |

&#x20;   OCR Cue Analysis       Brand-Domain Check

&#x20;         |                       |

&#x20;         +-----------+-----------+

&#x20;                     |

&#x20;            Explainable Risk Engine

&#x20;                     |

&#x20;            Final Risk Assessment

&#x20;                     |

&#x20;       Safe / Suspicious / High Risk / Critical

&#x20;                     |

&#x20;             FRONTEND RESULTS

```



Direct URL analysis uses the URL-model signal. QR analysis can additionally use OCR-context and brand-domain signals.



\## 4. Risk Assessment Methodology



QuishShield uses three independent warning families:



1\. \*\*URL-model warning:\*\* Generated when the predicted phishing probability reaches or exceeds the configured threshold of 0.45.

2\. \*\*OCR-context warning:\*\* Generated when one or more social-engineering cue families are detected in text extracted from a QR image.

3\. \*\*Brand-domain mismatch:\*\* Generated when a recognised brand claim in the QR image does not match the destination domain associated with that brand.



Multiple OCR cue families count as one independent warning family in the final risk-category calculation.



\### Risk Categories



| Category | Assessment rule |

|---|---|

| Safe | No warning families detected and applicable checks completed successfully |

| Suspicious | One warning family detected, or evidence is incomplete |

| High Risk | Two independent warning families detected |

| Critical | Three independent warning families detected |



Direct URL scans do not have OCR or brand evidence. Therefore, direct URL results are limited to Safe or Suspicious under the current risk-engine design.



The risk score is an application-generated assessment indicator. It should not be interpreted as a mathematically calibrated probability of real-world compromise.



\## 5. Machine Learning Model



The active application uses a frozen \*\*HistGradientBoosting\*\* model for URL phishing classification.



| Property | Configuration |

|---|---|

| Model | HistGradientBoosting |

| URL features | 23 |

| Phishing threshold | 0.45 |

| Class 0 | Phishing |

| Class 1 | Legitimate |

| Model artifact | `ml-backend/quishshield\_model.joblib` |



The application loads the saved production model artifact. The model is not retrained during normal application startup.



\### Research Experiment Results



A separate hostname-grouped holdout experiment produced the following recorded results:



| Metric | Result |

|---|---:|

| Test samples | 59,859 |

| Accuracy | 99.3785% |

| Phishing precision | 99.7728% |

| Phishing recall | 99.0915% |

| Phishing F1-score | 99.4310% |

| True positives | 32,502 |

| False negatives | 298 |

| False positives | 74 |

| True negatives | 26,985 |



The saved experiment report identifies its model as `Pipeline`. These figures are presented as a separate research experiment and should not be interpreted as independently verified performance metrics for the currently deployed HistGradientBoosting artifact.



\## 6. Technology Stack



\### Frontend

\- React

\- TypeScript

\- Vite

\- Tailwind CSS

\- TanStack

\- Vitest



\### Backend

\- Python

\- Flask

\- Flask-CORS

\- scikit-learn

\- NumPy

\- Pandas

\- Joblib

\- OpenCV

\- EasyOCR

\- PyTorch



\## 7. Project Structure



```text

QuishShield/

│

├── README.md

│

├── docs/

│   ├── ARCHITECTURE.md

│   ├── FINAL\_AUDIT\_REPORT.md

│   ├── FINAL\_PROJECT\_REPORT.md

│   └── TESTING\_REPORT.md

│

├── ml-backend/

│   ├── app.py

│   ├── quishshield\_model.joblib

│   ├── requirements.txt

│   ├── brand\_context.py

│   ├── train\_model.py

│   ├── test\_api.py

│   ├── test\_risk\_engine.py

│   └── other backend modules and tests

│

└── quishshield-security-dashboard-main/

&#x20;   ├── package.json

&#x20;   ├── package-lock.json

&#x20;   ├── index.html

&#x20;   ├── src/

&#x20;   ├── public/

&#x20;   └── frontend configuration files

```



\## 8. Installation and Setup



\### Prerequisites



Install the following:



\- Python 3.12 recommended

\- Node.js 20 or later

\- npm

\- Git (optional, for cloning the repository)



\### Step 1: Clone the Repository



```bash

git clone https://github.com/projectmini009/QuishShield-Final.git

cd QuishShield-Final

```



Alternatively, download and extract the repository ZIP file.



\### Step 2: Set Up the Backend



Open a terminal in the project root and run:



```powershell

cd ml-backend



python -m venv .venv



.\\.venv\\Scripts\\Activate.ps1



python -m pip install --upgrade pip



pip install -r requirements.txt

```



If PowerShell blocks virtual-environment activation, use the Python executable directly:



```powershell

.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt

```



\### Step 3: Start the Backend



From the `ml-backend` directory:



```powershell

python app.py

```



The Flask backend runs at:



```text

http://127.0.0.1:5000

```



\### Step 4: Set Up the Frontend



Open a second terminal:



```powershell

cd quishshield-security-dashboard-main



npm install

```



\### Step 5: Start the Frontend



```powershell

npm run dev

```



Open the local URL displayed by Vite in your browser. The default development address is:



```text

http://localhost:8080

```



Keep both backend and frontend terminals running while using the application.



\## 9. Backend API Endpoints



| Method | Endpoint | Purpose |

|---|---|---|

| GET | `/api/health` | Check backend and model status |

| POST | `/api/analyze` | Analyze a directly submitted URL |

| POST | `/api/scan/qr` | Decode and inspect an uploaded QR image |

| POST | `/api/scan/qr/analyze` | Perform combined QR, URL, OCR, and risk analysis |



The QR endpoints accept uploaded image data. The direct URL endpoint accepts URL data in the request body.



\## 10. Testing



\### Backend Tests



From the `ml-backend` directory:



```powershell

python -m unittest test\_api test\_risk\_engine test\_audit\_fixes

```



\### Frontend Tests



From the frontend directory:



```powershell

npm test

```



\### TypeScript Check



```powershell

npx tsc --noEmit

```



\### Production Build



```powershell

npm run build

```



\## 11. Limitations



\- QuishShield is an academic research prototype, not a certified security product.

\- The application does not open scanned URLs or inspect the actual destination website content.

\- The application does not currently use Google Web Risk, VirusTotal, or another live threat-intelligence reputation service.

\- OCR accuracy can vary depending on image quality, text size, fonts, and orientation.

\- Brand recognition and domain matching are limited to the brands and domain information supported by the application.

\- Machine-learning predictions may produce false positives or false negatives.

\- A Safe result does not guarantee that a URL is harmless.



Users should independently verify suspicious links and avoid entering credentials on websites they do not trust.



\## 12. Future Enhancements



Potential future improvements include:



\- Integration with live threat-intelligence services.

\- Expansion of recognised brands and official-domain information.

\- Improved OCR accuracy and multilingual text support.

\- Additional URL and QR-code datasets.

\- Further evaluation against unseen phishing samples.

\- Expanded explainability and reporting capabilities.



\## 13. Academic Project Information



\*\*Project Title:\*\* QuishShield: An Explainable Context-Aware Framework for QR Code Phishing Detection



\*\*Project Type:\*\* Academic Mini Project



\*\*Primary Objective:\*\* To develop an explainable web application that combines URL-based machine learning, QR-code decoding, OCR-based social-engineering analysis, and brand-domain consistency checks to identify potential QR-code phishing threats.



\---



\*\*Repository:\*\* https://github.com/projectmini009/QuishShield-Final



\*\*Note:\*\* This project is intended for educational, demonstration, and research purposes.S
