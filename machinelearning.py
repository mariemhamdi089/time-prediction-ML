import streamlit as st
import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df_finished_tasks = pd.read_excel("C:/Users/marie/Documents/Python Scripts/tache.xls", sheet_name="Tache")

features = df_finished_tasks[["Type_tache", "Statut", "Composants", "Estimation_original", "Ratio_travail", "priorité"]]
target = df_finished_tasks[["Temps_passé"]]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=2023)

# Polynomial Regression
poly_degree = 3
poly_features = PolynomialFeatures(degree=poly_degree, include_bias=False)

X_train_poly = poly_features.fit_transform(X_train)
lr = LinearRegression()
poly_model = lr.fit(X_train_poly, y_train)

X_test_poly = poly_features.transform(X_test)
y_test_pred = poly_model.predict(X_test_poly)

# Streamlit App
def main():
    st.title('Polynomial Regression Streamlit App')

    # Sidebar
    st.sidebar.header('User Input')
    user_input = get_user_input()
    
    # Display prediction
    st.subheader('Prediction:')
    prediction = make_prediction(user_input)
    st.write(f'Predicted Time: {prediction:.2f} hours')

def get_user_input():
    type_tache = st.sidebar.selectbox('Type of Task', df_finished_tasks['Type_tache'].unique())
    statut = st.sidebar.selectbox('Status', df_finished_tasks['Statut'].unique())
    composants = st.sidebar.selectbox('Components', df_finished_tasks['Composants'].unique())
    estimation_original = st.sidebar.slider('Original Estimation', min_value=0, max_value=100, value=50)
    ratio_travail = st.sidebar.slider('Work Ratio', min_value=0.0, max_value=1.0, value=0.5)
    priorite = st.sidebar.slider('Priority', min_value=0, max_value=10, value=5)

    user_input = pd.DataFrame({
        'Type_tache': [type_tache],
        'Statut': [statut],
        'Composants': [composants],
        'Estimation_original': [estimation_original],
        'Ratio_travail': [ratio_travail],
        'priorité': [priorite]
    })

    return user_input

def make_prediction(user_input):
    user_input_poly = poly_features.transform(user_input)
    prediction = poly_model.predict(user_input_poly)
    return prediction[0]

if __name__ == '__main__':
    main()


