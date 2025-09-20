# Introducción
Este proyecto utiliza el dataset de Alzheimer disponible en Kaggle, el cual contiene información clínica, demográfica y de estilo de vida de pacientes.  
El objetivo es aplicar técnicas de Machine Learning y Deep Learning para predecir el diagnóstico del paciente a partir de sus características.  

### Integrantes ###

- Emanuel Quintero
- Nicolas Ospina
- Martin Valencia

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
  `Gender`, `Ethnicity`, `EducationLevel`, `DoctorInCharge` (esta no se tomó en cuenta, ya que es un dato sensible y no aportaba).

- **Binarias (Sí/No o 0/1):**  
  `Smoking`, `AlcoholConsumption`, `PhysicalActivity`, `DietQuality`, `SleepQuality`, `FamilyHistoryAlzheimers`,  
  `CardiovascularDisease`, `Diabetes`, `Depression`, `HeadInjury`, `Hypertension`,  
  `MemoryComplaints`, `BehavioralProblems`, `ADL`, `Confusion`,  
  `Disorientation`, `PersonalityChanges`, `DifficultyCompletingTasks`, `Forgetfulness`.

- **Target:**  
  `Diagnosis` (clasificación del estado cognitivo del paciente).

---

### c. Protocolo de adquisición de datos
Según la fuente del dataset en Kaggle, los datos provienen de un **estudio clínico de pacientes con factores de riesgo y evaluación cognitiva**.  
La recopilación incluye historiales médicos, cuestionarios estandarizados (como el **MMSE – Mini-Mental State Examination**) y diagnósticos médicos certificados.  
Se trata de datos recolectados de pacientes en un entorno clínico supervisado.

---

# 2. Análisis exploratorio de datos (EDA)

Análisis exploratorio de datos para entender mejor las características del dataset.  
 
- Distribuciones de variables numéricas y categóricas.  
- Estadísticos descriptivos (media, mediana, desviación estándar, etc.).  
- Correlaciones entre variables.  
- Relación entre variables predictoras y la variable objetivo (`Diagnosis`).  

---------

Analisis:

https://github.com/niosto/Models-Comparison/blob/main/data_study.ipynb

-----------


# 3. Procesamiento de datos

El preprocesamiento aplicado:  

<img width="1500" height="510" alt="Diagrama de Procesamiento" src="https://github.com/user-attachments/assets/68afd6a6-0f48-4a04-87b4-f1c05412a195" />


- Se han eliminado columnas no relevantes como el codigo del doctor encargado
- Se han dividido los conjuntos de datos correspondientes
- Se ha realizado un escalamiento para un procesamiento unánime
- Se dividieronn los datos en `X_train`, `X_val` y `X_test` en proporciones justificadas 70/15/15. KNN y DNN

---

# 4. Entrenamiento de modelos

Se entrenaron **tres modelos diferentes**:  
- k-Nearest Neighbors (kNN). 
https://github.com/niosto/Models-Comparison/blob/main/kNN.ipynb 

- Random Forest.  
https://github.com/niosto/Models-Comparison/blob/main/random_forest.ipynb

- Red Neuronal Profunda (DNN) 
https://github.com/niosto/Models-Comparison/blob/main/DNN.ipynb 

### Comparaciones: ###

------

<img width="554" height="80" alt="image" src="https://github.com/user-attachments/assets/7c49b373-eace-420e-b81c-a7d785220c52" />

------


<img width="550" height="81" alt="image" src="https://github.com/user-attachments/assets/807ff242-aaa8-42c6-89ae-a2ad8849a432" />


-----


<img width="549" height="80" alt="image" src="https://github.com/user-attachments/assets/39491598-e996-4b2f-8a5e-d2bb2993993b" />

-----


 https://github.com/niosto/Models-Comparison/blob/main/comparative_table.ipynb

--------



Además, se responderán las siguientes preguntas:  
- ¿Cuál modelo tuvo mejor desempeño?:
- el modelo con el mejor desempeño fue el random forest

- ¿Alguno presentó overfitting o underfitting?: 
- Ninguno de los modelos parece presentar overfitting o underfitting, los valores predecidos son consistentes en las validaciones, entrenamiento y testeo.
- La red neuronal presenta menor aprendizaje de los datos de entrenamiento que a pesar de reintentar con varias configuraciones de capas, seeds, neuronas, optimizaciones y funciones de activación no se presentaron mejoras, posiblemente la función de error quedó en zona de un mínimo local

- ¿Cuál modelo se seleccionaría para producción y por qué?: 
- Random Forest, aparte de presentar un mejor desempeño, es un modelo que trabaja bien con este tipo de conjunto de datos

---

# 5. Prueba con muestra artificial

En esta sección se generará una muestra artificial (un paciente ficticio con valores inventados) y se ingresará al modelo seleccionado.  

Vista de la muestra:
https://github.com/niosto/Models-Comparison/blob/main/Dato_inventado.csv

Modelo con muestra:
https://github.com/niosto/Models-Comparison/blob/main/random_forest.ipynb

Se debe responder:  
- ¿El resultado de la predicción tiene sentido clínico?: 
- Si ya que es un dato derivado del dataset original
- ¿Qué ocurriría si se modificaran una o más variables de la muestra (ejemplo: aumentar edad, empeorar calidad de sueño, etc.)?:
- Si se modificaran variables de este registro podríamos observar cuales son los pesos a los que los modelos están asignando mayor importancia en la predicción y saber por que tanto el KNN como el DNN tienden a tener un mayor error en los falsos positivos que no detectó con alzheimer pero si lo tenían.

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

---

# Conclusiones
En esta sección se presentarán las conclusiones finales del proyecto, incluyendo:  
- Hallazgos clave del análisis exploratorio.  
- Justificación de las decisiones de preprocesamiento.  
- Comparación de desempeño de los modelos.  
- Elección del modelo final.  
- Reflexión sobre la aplicabilidad de la solución en un contexto clínico.

---

# Referencias
- Dataset de Alzheimer en Kaggle: https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset  
- Documentación oficial de scikit-learn: https://scikit-learn.org/stable/  
- Documentación oficial de TensorFlow: https://www.tensorflow.org/  
