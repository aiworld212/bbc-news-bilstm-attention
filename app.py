import streamlit as st
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Layer

# -----------------------------------
# Define AttentionLayer (REQUIRED)
# -----------------------------------
class AttentionLayer(Layer):
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(
            shape=(input_shape[-1], 1),
            initializer="glorot_uniform",
            trainable=True
        )
        self.b = self.add_weight(
            shape=(input_shape[1], 1),
            initializer="zeros",
            trainable=True
        )
        super().build(input_shape)

    def call(self, inputs):
        e = tf.keras.backend.tanh(
            tf.keras.backend.dot(inputs, self.W) + self.b
        )
        a = tf.keras.backend.softmax(e, axis=1)
        output = inputs * a
        return tf.keras.backend.sum(output, axis=1)

# -----------------------------------
# Load model & tools
# -----------------------------------
@st.cache_resource
def load_model_and_tools():
    model = tf.keras.models.load_model(
        "bbc_news_bilstm_attention.keras",
        custom_objects={"AttentionLayer": AttentionLayer}
    )

    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    with open("label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)

    return model, tokenizer, label_encoder

model, tokenizer, label_encoder = load_model_and_tools()

MAX_LEN = 300

# -----------------------------------
# Streamlit UI
# -----------------------------------
st.title("📰 BBC News Topic Classifier")
st.write("Multi-class news classification using Bi-LSTM + Attention")

text = st.text_area("Enter news article text")

if st.button("Predict"):
    if text.strip() == "":
        st.warning("Please enter some text.")
    else:
        seq = tokenizer.texts_to_sequences([text])
        pad = pad_sequences(seq, maxlen=MAX_LEN, padding="post")
        pred = model.predict(pad)

        class_id = pred.argmax()
        confidence = pred.max()
        category = label_encoder.classes_[class_id]

        st.success(f"🟢 Predicted Category: **{category.upper()}**")
        st.info(f"Confidence: {confidence:.2f}")
