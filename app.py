
import streamlit as st
import tensorflow as tf
import numpy as np
import json

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🤖",
    layout="centered"
)

# Cargar el modelo y las etiquetas
@st.cache_resource
def cargar_modelo():
    modelo = tf.keras.models.load_model(
        "modelo.keras",
        compile=False
    )

    with open("labels.json", "r", encoding="utf-8") as f:
        datos = json.load(f)

    return modelo, datos["classes"]


modelo, clases = cargar_modelo()


# Determinar el departamento
def obtener_departamento(intencion):

    if intencion in [
        "cancel_order",
        "check_cancellation_fee"
    ]:
        return "Cancelaciones"

    if intencion in [
        "payment_issue",
        "check_payment_methods",
        "check_invoice",
        "get_invoice",
        "check_refund_policy",
        "get_refund",
        "track_refund"
    ]:
        return "Facturación"

    if intencion in [
        "recover_password",
        "registration_problems",
        "create_account",
        "delete_account",
        "edit_account",
        "switch_account"
    ]:
        return "Soporte técnico"

    if intencion in [
        "delivery_options",
        "delivery_period",
        "change_order",
        "place_order",
        "track_order",
        "change_shipping_address",
        "set_up_shipping_address"
    ]:
        return "Operaciones"

    return "Atención al cliente"


# Calcular prioridad mediante reglas
def obtener_prioridad(texto, intencion):

    texto = texto.lower()

    alertas = [
        "urgent",
        "immediately",
        "asap",
        "fraud",
        "charged twice",
        "emergency"
    ]

    if any(palabra in texto for palabra in alertas):
        return "Alta"

    if intencion in ["payment_issue", "complaint"]:
        return "Alta"

    if intencion in [
        "cancel_order",
        "recover_password",
        "get_refund"
    ]:
        return "Media"

    return "Baja"


# Generar respuesta sugerida
def generar_respuesta(intencion, departamento):

    respuestas = {
        "cancel_order":
        "Estimado cliente, hemos recibido su solicitud de cancelación. Un agente revisará los detalles y le indicará los siguientes pasos.",

        "get_invoice":
        "Estimado cliente, gracias por contactarnos. El departamento de facturación revisará su solicitud de factura.",

        "check_invoice":
        "Estimado cliente, verificaremos la información de su factura y le responderemos lo antes posible.",

        "payment_issue":
        "Lamentamos el inconveniente con su pago. Nuestro equipo de facturación revisará el caso.",

        "recover_password":
        "Estimado cliente, nuestro equipo de soporte le orientará para recuperar el acceso a su cuenta.",

        "complaint":
        "Lamentamos la situación presentada. Hemos identificado su solicitud como una queja y recomendamos su revisión por un agente."
    }

    return respuestas.get(
        intencion,
        f"Estimado cliente, hemos recibido su solicitud. "
        f"El departamento de {departamento} revisará "
        f"su caso y le brindará orientación."
    )


# Interfaz de usuario
st.title("🤖 HelpDesk AI")
st.subheader("Sistema inteligente de atención al cliente")

st.write(
    "Esta aplicación utiliza inteligencia artificial "
    "para clasificar solicitudes de soporte."
)

st.info(
    "Demostración académica: escriba el ticket en inglés. "
    "No introduzca información personal real."
)

ticket = st.text_area(
    "Escribe el problema del cliente:",
    placeholder="I need help with my invoice",
    height=150
)

if st.button("Analizar ticket", type="primary"):

    if not ticket.strip():
        st.warning("Escribe un ticket para analizar.")

    else:
        entrada = tf.constant(
            [[ticket]],
            dtype=tf.string
        )

        resultado = modelo.predict(
            entrada,
            verbose=0
        )[0]

        indice = int(np.argmax(resultado))

        intencion = clases[indice]
        confianza = float(resultado[indice]) * 100

        departamento = obtener_departamento(intencion)
        prioridad = obtener_prioridad(ticket, intencion)

        respuesta = generar_respuesta(
            intencion,
            departamento
        )

        st.success("Análisis completado")

        st.subheader("Resultado de la IA")
        st.write("**Intención:**", intencion)
        st.write("**Departamento:**", departamento)
        st.write("**Prioridad:**", prioridad)
        st.write(
            "**Confianza:**",
            f"{confianza:.2f}%"
        )

        if confianza < 45:
            st.warning(
                "La confianza es baja. "
                "Se recomienda revisión humana."
            )

        st.subheader("Respuesta sugerida")

        st.text_area(
            "Respuesta para el cliente:",
            value=respuesta,
            height=160
        )

        st.caption(
            "Respuesta orientativa. Debe ser revisada "
            "antes de enviarse al cliente."
        )

st.divider()
st.caption(
    "Proyecto académico - Computación en la Nube"
)
