import streamlit as st
import pandas as pd

st.title("Driver Drowsiness & Yawning Detection Dashboard")

# Read logs
try:
    df = pd.read_csv("events.log", names=["timestamp", "event"], sep=",")
    st.write("### Event Log")
    st.dataframe(df)

    # Event counts
    st.write("### Event Summary")
    st.bar_chart(df["event"].value_counts())

except Exception:
    st.warning("No events logged yet. Run main.py first!")
