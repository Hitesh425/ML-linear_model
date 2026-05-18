# Machine Learning Pipeline: Linear Regression

This project builds a clean, optimized Linear Regression pipeline to predict car selling prices using the CarDekho dataset. It achieves an R² score of ~79.4%.

---

## 🗺️ Pipeline Architecture

```mermaid
graph TD
    A[Raw Dataset: cardekho.csv] --> B[Data Cleaning & Feature Engineering]
    B --> C[Outlier Capping & Log Scaling]
    C --> D[One-Hot Encoding]
    D --> E[Train-Test Split & Standardization]
    E --> F[Linear Regression Model Fit]
    F --> G[Evaluation & Visualization]
    F --> H[Custom Prediction Function]
```

---

## 🔍 Section-by-Section Explanation

### 1. Libraries
We load core scientific and machine learning tools:
* `pandas`: For structured tabular data manipulation.
* `numpy`: For math operations (like log scaling).
* `matplotlib`: To generate a visualization of our results.
* `sklearn`: The machine learning engine, handling splitting, scaling, linear training, and metrics.

### 2. Loading the Dataset
```python
df = pd.read_csv("cardekho.csv")
df.columns = df.columns.str.strip().str.lower()
```
We load the CSV and sanitize the columns to prevent errors caused by leading or trailing whitespace, and force everything to lowercase.

### 3. Feature Engineering
```python
df['car_age'] = 2026 - df['year']
df.drop(['year', 'name'], axis=1, inplace=True)
```
Raw calendar years don't tell the model a clear story. We convert the manufacture year to a relative `car_age` based on the current calendar year. The raw year is then dropped along with `name` (which has too many unique values to encode).

### 4. Cleaning Numerical Columns
The columns `mileage`, `engine`, and `max_power` initially contain text labels (e.g., `"20.0 km/ltr"`, `"1200 CC"`, `"80 bhp"`). 
```python
df['mileage(km/ltr/kg)'] = df['mileage(km/ltr/kg)'].astype(str).str.extract(r'(\d+\.?\d*)')[0].astype(float)
```
We use regular expressions (`r'(\d+\.?\d*)'`) to extract only the integer or decimal numbers, converting the values to pure floats so that our regression algorithm can compute them.

### 5. Handling Missing Values
```python
df.fillna(df.median(numeric_only=True), inplace=True)
```
Instead of deleting records containing empty values (`NaN`), we replace them with the median of each numeric column. The median is chosen over the mean because it is not distorted by extreme outliers.

### 6. Removing Outliers
```python
df = df[df['selling_price'] < df['selling_price'].quantile(0.95)]
```
Extremely expensive luxury cars behave very differently compared to everyday standard commuter vehicles. We drop the top 5% most expensive vehicles to help the Linear Regression model focus on standard consumer trends.

### 7. Transform Features & Target
```python
df['km_driven'] = np.log(df['km_driven'] + 1)
y = np.log(y)
```
Variables like mileage driven and car price are highly skewed towards smaller amounts. Taking the **logarithm** flattens this skew, producing a standard bell curve. This satisfies one of the fundamental assumptions of linear models, boosting accuracy.

### 8. One-Hot Encoding
```python
df = pd.get_dummies(df, drop_first=True)
```
Linear regression cannot calculate text words like `"Diesel"` or `"Manual"`. We split categorical options into individual binary columns (`0` or `1`). `drop_first=True` prevents multi-collinearity (the "dummy variable trap") by dropping one redundant category since its state is already represented when all other category columns are `0`.

### 9. Split and Scale
```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```
1. **Split**: We divide the dataset: 80% to train the model, and 20% reserved for testing predictions.
2. **Scaling**: Linear models perform best when all numerical inputs are on a similar scale (e.g., mean of 0, variance of 1). We fit the scaler **only** on `X_train` to prevent test-set information leaking into the training pipeline.

### 10. Training and Evaluating
```python
model = LinearRegression()
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
```
We fit our coefficients to the training data and produce predictions. Because the model was trained on the logarithm of the price, we reverse it using `np.exp()` to restore the real prices in local currency before calculating standard metrics:
* **$R^2$ Score**: Tells us how much variance is explained by the model (currently ~79.4%).
* **MAE / RMSE**: Show average dollar error bounds of predicted values vs true values.

### 11. Plotting the Graph
We plot a scatter plot of **Actual Price** vs **Predicted Price**. A dotted red line is plotted diagonally representing where a *perfect prediction* would reside. Points close to the line are excellent predictions!

---

## 🔮 How Custom Prediction Works
When making a custom prediction, the input details must exactly match the formatting, engineering, columns, and scaling applied to the original dataset.

```python
def predict_custom_car(car_dict):
    df_new = pd.DataFrame([car_dict])
    df_new['km_driven'] = np.log(df_new['km_driven'] + 1)
    df_new = pd.get_dummies(df_new).reindex(columns=X.columns, fill_value=0)
    df_new_scaled = scaler.transform(df_new)
    return np.exp(model.predict(df_new_scaled))[0]
```
By re-indexing using `X.columns`, Pandas automatically handles columns that your new car didn't define (e.g., if you selected a Manual transmission, it puts a `1` there, and automatically populates `0` for the other options).
