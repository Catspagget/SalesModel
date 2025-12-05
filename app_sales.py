import streamlit as st
import pandas as pd 
import numpy as np 
 

st.title('Slaes Forecasting App')
st.markdown('Toy model to play classify iris flowers into \
            (setosa,versicolor,virginica) based on their sepal/petal \
            and length/width')

st.header("Plant Features")
col1,col2 = st.columns(2)

with col1:
    st.text("Sales Characteristics")
    sepal_l = st.slider("sepal length (cm)", min_value=1.2, max_value=8.0, value=5.1, step=0.1)
    sepal_w = st.slider("sepal width (cm)", min_value=2.0, max_value=4.4, value=3.0, step=0.1)

with col2:
    st.text("Times Features")
    petal_l = st.slider("petal length (cm)", min_value=1.0, max_value=7.0, value=3.5, step=0.1)
    petal_w = st.slider("petal width (cm)", min_value=0.1, max_value=2.5, value=1.0, step=0.1)

def predict(X):
    r = []
    for s_l, s_w, p_l, p_w in X:
        if p_l < 2.5:
            r.append("setosa")
        elif p_w >= 2.0 or p_l >= 5.0:
            r.append("virginica")
        else:
            r.append("versicolor")
    return np.array(r)

st.text("")
if st.button("Predict sales"):
    result = predict(np.array([[sepal_l, sepal_w, petal_l, petal_w]]))
    st.text(result[0])

st.text('')
st.text('')
