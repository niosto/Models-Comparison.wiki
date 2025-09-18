# 📂 Introducción
Este proyecto utiliza el dataset de Alzheimer disponible en Kaggle, el cual contiene información clínica, demográfica y de estilo de vida de pacientes. El objetivo es aplicar técnicas de Machine Learning y Deep Learning para predecir el diagnóstico del paciente a partir de sus características.

---

# 1. Análisis preliminar del problema

### a. Tipo de problema y variable objetivo
El dataset corresponde a pacientes con múltiples variables clínicas, demográficas y de estilo de vida, con una variable objetivo **`Diagnosis`** que indica la presencia o no de Alzheimer (o el estado cognitivo).  
Esto lo convierte en un **problema de clasificación supervisada**, ya que la tarea es predecir una categoría (diagnóstico) y no un valor numérico continuo.

---

### b. Clasificación de variables

- **Numéricas continuas:**  
  `Age`, `BMI`, `SystolicBP`, `DiastolicBP`, `CholesterolTotal`, `CholesterolLDL`, `CholesterolHDL`, `CholesterolTriglycerides`, `MMSE`, `FunctionalAssessment`.

- **Categóricas nominales:**  
  `Gender`, `Ethnicity`, `EducationLevel`, `DoctorInCharge`.

- **Binarias (Sí/No o 0/1):**  
  `Smoking`, `AlcoholConsumption`, `PhysicalActivity`, `DietQuality`, `SleepQuality`, `FamilyHistoryAlzheimers`,  
  `CardiovascularDisease`, `Diabetes`, `Depression`, `HeadInjury`, `Hypertension`,  
  `MemoryComplaints`, `BehavioralProblems`, `ADL`, `Confusion`,  
  `Disorientation`, `PersonalityChanges`, `DifficultyCompletingTasks`, `Forgetfulness`.

- **Target:**  
  `Diagnosis` (clasificación del estado cognitivo del paciente).

---

### c. Protocolo de adquisición de datos
Según la fuente del dataset en Kaggle, los datos provienen de un **estudio clínico de pacientes con factores de riesgo y evaluación cognitiva**. La recopilación incluye historiales médicos, cuestionarios estandarizados (como el **MMSE – Mini-Mental State Examination**) y diagnósticos médicos certificados.  
Se trata de datos recolectados de pacientes en un entorno clínico supervisado.

---

# 6. Estrategias de validación cruzada

### K-Fold Cross Validation
- Divide el dataset en *k* subconjuntos del mismo tamaño.  
- Se entrena el modelo *k* veces, usando en cada iteración *k-1* folds para entrenar y 1 fold distinto para validar.  
- Al final se promedia el desempeño.  
- **Beneficio:** reduce la dependencia en una sola división train/test y da una estimación más robusta del rendimiento.  
- **Aplicabilidad:** muy útil para este dataset porque no es extremadamente grande y los datos clínicos suelen ser limitados.

---

### Leave-One-Out Cross Validation (LOOCV)
- Caso especial de K-Fold donde *k = número de muestras*.  
- Cada iteración entrena con todos los datos menos 1, y valida con esa única muestra.  
- **Beneficio:** maximiza el uso de datos para entrenamiento.  
- **Desventaja:** muy costoso computacionalmente si el dataset es grande.  
- **Aplicabilidad:** podría usarse aquí porque el dataset de Alzheimer no es gigante, pero en la práctica K-Fold es más eficiente.

---

### Comparación con esquema tradicional (train/val/test)
- El esquema tradicional depende de una sola partición, lo cual puede sesgar los resultados.  
- K-Fold y LOOCV ofrecen métricas más estables y confiables, aunque a costa de mayor tiempo de cómputo.  
- Para este proyecto, **K-Fold es la mejor opción** porque equilibra robustez y costo computacional.
