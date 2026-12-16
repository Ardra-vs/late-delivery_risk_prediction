import json
import streamlit as st
import pymysql
import pandas as pd
from xgboost import XGBClassifier

DAYS_BY_MODE = {'Same Day': 0, 'First Class': 1,
                'Second Class': 2, 'Standard Class': 4}


def connect():
    return pymysql.connect(host='localhost', user='root',
                           password=st.secrets['mysql_password'], database='late_delivery')


def load_model():
    model = XGBClassifier()
    model.load_model('late_delivery_model.json')
    with open('late_delivery_meta.json') as f:
        meta = json.load(f)
    return model, meta


def predict_page(cursor, conn, model, meta):
    mode = st.selectbox('Shipping mode', list(DAYS_BY_MODE))
    days = DAYS_BY_MODE[mode]
    st.write('Scheduled days:', days)
    hour = st.slider('Order hour', 0, 23, 11)

    if st.button('Predict'):
        feature = pd.DataFrame(
            [[days, meta['mappings']['Shipping Mode'][mode], hour]],columns=meta['features'])
        score = float(model.predict_proba(feature)[0][1])

        if score >= meta['threshold']:
            result = 'Late'
            st.error('At risk of late delivery')
        else:
            result = 'On-time'
            st.success('Not flagged as late risk')

        col1, col2 = st.columns(2)
        col1.metric('Late-risk score', f'{score:.1%}')
        col2.metric('Alert threshold', f"{meta['threshold']:.1%}")
        st.progress(score)

        q1 = '''insert into predictions
                (created_at, scheduled_days, shipping_mode, order_hour,
                 late_probability, threshold, prediction)
                values (NOW(), %s, %s, %s, %s, %s, %s)'''
        cursor.execute(q1, [days, mode, hour, score, meta['threshold'], result])
        conn.commit()
        st.write(f'Data saved as record #{cursor.lastrowid}')

def history_page(cursor, conn):
    columns = ['id', 'created_at', 'scheduled_days', 'shipping_mode',
               'order_hour', 'late_probability', 'prediction', 'actual_outcome']
    cursor.execute(f"select {', '.join(columns)} from predictions order by id desc")
    history = pd.DataFrame(list(cursor.fetchall()), columns=columns)

    if history.empty:
        st.info('No orders checked yet')
        return

    # Summary cards (all records)
    col1, col2, col3 = st.columns(3)
    col1.metric('Orders checked', len(history))
    col2.metric('Flagged', int((history['prediction'] == 'Late').sum()))
    col3.metric('Not flagged', int((history['prediction'] == 'On-time').sum()))

    # Filters
    results = st.multiselect('Prediction', ['Late', 'On-time'],
                             default=['Late', 'On-time'])
    modes = st.multiselect('Shipping mode', list(DAYS_BY_MODE),
                           default=list(DAYS_BY_MODE))
    only_open = st.checkbox('Only orders without a real outcome')

    view = history[history['prediction'].isin(results)
                   & history['shipping_mode'].isin(modes)]
    if only_open:
        view = view[view['actual_outcome'].isna()]

    st.dataframe(view, hide_index=True)

    # Record what actually happened
    st.subheader('Record a real outcome')
    record_id = st.selectbox('Order record', history['id'].tolist())
    outcome = st.selectbox('What happened', ['Late', 'On-time'])
    if st.button('Save outcome'):
        cursor.execute('update predictions set actual_outcome=%s where id=%s',
                       [outcome, int(record_id)])
        conn.commit()
        st.session_state['message'] = f'Outcome saved for record #{record_id}'
        st.rerun()
    if 'message' in st.session_state:
        st.success(st.session_state.pop('message'))


def main():
    st.set_page_config(page_title='Late Delivery Risk', layout='wide')
    st.title('LATE DELIVERY RISK PREDICTION')

    model, meta = load_model()
    try:
        conn = connect()
    except pymysql.MySQLError as e:
        st.error(f'Could not connect to MySQL: {e}')
        st.stop()
    cursor = conn.cursor()

    st.sidebar.header('Model details')
    st.sidebar.write('XGBoost classifier')
    st.sidebar.write(f"Test ROC-AUC: {meta['test_auc']:.3f}")
    st.sidebar.write(f"Alert threshold: {meta['threshold']:.3f}")
    st.sidebar.write(f"Inputs: {len(meta['features'])}")

    page = st.sidebar.radio('Menu', ['Check an order', 'History'])
    if page == 'Check an order':
        predict_page(cursor, conn, model, meta)
    else:
        history_page(cursor, conn)

    conn.close()


main()