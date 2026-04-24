import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score


# =====================================================
# Настройки страницы Streamlit
# =====================================================
st.set_page_config(
    page_title="Credit Risk Scoring Dashboard",  # Название страницы
    page_icon="🏦",                               # Иконка
    layout="wide"                                # Широкий формат
)


# =====================================================
# Загрузка данных
# =====================================================
@st.cache_data  # Кэшируем, чтобы не читать файл каждый раз заново
def load_data():
    df = pd.read_csv("data/credit_scoring_dataset.csv")
    return df

df = load_data()


# =====================================================
# Выбор признаков и целевой переменной
# =====================================================
# Признаки (характеристики клиента)
feature_cols = [
    "age",
    "monthly_income",
    "employment_years",
    "loan_amount",
    "loan_term_months",
    "interest_rate",
    "past_due_30d",
    "inquiries_6m",
]

# X — входные данные, y — целевая переменная (default / non-default)
X = df[feature_cols]
y = df["target"]


# =====================================================
# Обучение модели Random Forest
# =====================================================
@st.cache_resource  # Кэшируем модель, чтобы не обучать её при каждом обновлении
def train_model(X, y):

    # Делим данные на обучающую и тестовую выборки (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y  # сохраняем баланс классов
    )

    # Создаём модель Random Forest
    model = RandomForestClassifier(
        n_estimators=300,        # количество деревьев
        max_depth=4,             # глубина деревьев
        min_samples_leaf=10,     # минимальное число объектов в листе
        class_weight="balanced", # балансировка классов
        random_state=42
    )

    # Обучаем модель
    model.fit(X_train, y_train)

    # Предсказание вероятностей дефолта
    p_default = model.predict_proba(X_test)[:, 1]

    # Перевод вероятностей в классы (0/1)
    y_pred = (p_default >= 0.5).astype(int)

    # Метрики качества модели
    metrics = {
        "ROC-AUC": roc_auc_score(y_test, p_default),
        "PR-AUC": average_precision_score(y_test, p_default),
        "Accuracy": accuracy_score(y_test, y_pred)
    }

    return model, metrics


# Обучаем модель
model, metrics = train_model(X, y)


# =====================================================
# Заголовок интерфейса
# =====================================================
st.title("🏦 Система оценки кредитного риска")

st.write(
    "Инструмент для сотрудников банка, позволяющий оценить вероятность дефолта клиента."
)


# =====================================================
# Боковая панель (информация о модели)
# =====================================================
st.sidebar.header("Информация о модели")

st.sidebar.write("**Используемая модель:** Random Forest")

# Отображение метрик
st.sidebar.metric("ROC-AUC", f"{metrics['ROC-AUC']:.4f}")
st.sidebar.metric("PR-AUC", f"{metrics['PR-AUC']:.4f}")
st.sidebar.metric("Точность (Accuracy)", f"{metrics['Accuracy']:.4f}")

# Порог принятия решения (регулируется пользователем)
threshold = st.sidebar.slider(
    "Порог принятия решения",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05
)

# Пояснение к порогу
st.sidebar.caption(
    "Низкий порог — больше отказов, меньше риска. "
    "Высокий порог — больше одобрений, но выше риск."
)


# =====================================================
# Ввод данных клиента
# =====================================================
st.subheader("Данные клиента")

# Делим форму на 2 колонки
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Возраст", 18, 100, 29)
    monthly_income = st.number_input("Ежемесячный доход", 0.0, 1_000_000.0, 32000.0)
    employment_years = st.number_input("Стаж работы (лет)", 0.0, 50.0, 3.5)
    loan_amount = st.number_input("Сумма кредита", 0.0, 5_000_000.0, 650000.0)

with col2:
    loan_term_months = st.number_input("Срок кредита (мес.)", 1, 120, 48)
    interest_rate = st.number_input("Процентная ставка (%)", 0.0, 100.0, 33.0)
    past_due_30d = st.number_input("Просрочки (30+ дней)", 0, 20, 2)
    inquiries_6m = st.number_input("Запросы за 6 месяцев", 0, 30, 4)


# =====================================================
# Кнопка расчёта риска
# =====================================================
if st.button("Оценить риск", type="primary"):

    # Формируем DataFrame из введённых данных
    new_application = pd.DataFrame([{
        "age": age,
        "monthly_income": monthly_income,
        "employment_years": employment_years,
        "loan_amount": loan_amount,
        "loan_term_months": loan_term_months,
        "interest_rate": interest_rate,
        "past_due_30d": past_due_30d,
        "inquiries_6m": inquiries_6m,
    }])

    # Предсказание вероятности дефолта
    p_default = model.predict_proba(new_application[feature_cols])[:, 1][0]
    p_non_default = 1 - p_default

    # Принятие решения
    decision = "REJECT" if p_default >= threshold else "APPROVE"

    # Уровень риска
    if p_default < 0.35:
        risk_level = "Low risk"
    elif p_default < 0.60:
        risk_level = "Medium risk"
    else:
        risk_level = "High risk"


    # =====================================================
    # Вывод результата
    # =====================================================
    st.divider()
    st.subheader("Результат подсчета")

    r1, r2, r3 = st.columns(3)

    r1.metric("Вероятность дефолта", f"{p_default:.2%}")
    r2.metric("Вероятность возврата", f"{p_non_default:.2%}")
    r3.metric("Уровень риска", risk_level)

    # Цветное решение
    if decision == "APPROVE":
        st.success("Решение: ОДОБРИТЬ")
    else:
        st.error("Решение: ОТКАЗАТЬ")

    # Отображаем введённые данные
    st.write("### Данные заявки")
    st.dataframe(new_application)

    # Интерпретация результата
    st.write("### Интерпретация")
    st.write(
        f"Модель оценивает вероятность дефолта как **{p_default:.2%}**. "
        f"При текущем пороге **{threshold:.2f}** рекомендуется решение: **{decision}**."
    )


# =====================================================
# Важность признаков
# =====================================================
st.divider()
st.subheader("Важность признаков")

feature_importance = pd.DataFrame({
    "Feature": feature_cols,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

# Таблица
st.dataframe(feature_importance, use_container_width=True)

# График
st.bar_chart(feature_importance.set_index("Feature"))