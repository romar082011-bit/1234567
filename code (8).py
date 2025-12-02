"""
Усовершенствованная система предсказания рейтингов книг
С учетом временной природы данных и специфики задачи
"""
import pandas as pd
import numpy as np
import os
import warnings
from datetime import datetime, timedelta
from collections import Counter
from scipy import stats

# ML библиотеки
from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.cluster import KMeans
import joblib

# Попытка импорта продвинутых библиотек
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    print("XGBoost не установлен")
    XGB_AVAILABLE = False

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    print("LightGBM не установлен")
    LGB_AVAILABLE = False

# Визуализация
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
    plt.style.use('seaborn-v0_8-darkgrid')
except ImportError:
    PLOTTING_AVAILABLE = False

warnings.filterwarnings('ignore')

# ============================================================================
# ФУНКЦИИ ЗАГРУЗКИ ДАННЫХ
# ============================================================================

def load_and_validate_data():
    """Загрузка и проверка структуры данных"""
    
    print("=" * 60)
    print("ЗАГРУЗКА И ПРОВЕРКА ДАННЫХ")
    print("=" * 60)
    
    # Список необходимых файлов
    required_files = ['train.csv', 'test.csv', 'books.csv', 'users.csv']
    
    # Проверяем существование файлов
    available_files = {}
    for file in required_files:
        if os.path.exists(file):
            available_files[file] = file
        elif os.path.exists(f'../input/{file}'):
            available_files[file] = f'../input/{file}'
        elif os.path.exists(f'/kaggle/input/book-rating-prediction/{file}'):
            available_files[file] = f'/kaggle/input/book-rating-prediction/{file}'
        else:
            print(f"✗ Файл {file} не найден")
    
    # Загружаем доступные файлы
    data = {}
    for file_type, file_path in available_files.items():
        try:
            data[file_type.replace('.csv', '')] = pd.read_csv(file_path)
            print(f"✓ Загружен: {file_type}")
        except Exception as e:
            print(f"✗ Ошибка загрузки {file_type}: {e}")
    
    return data

def create_demo_data():
    """Создание демо-данных если файлы не найдены"""
    print("Создание демо-данных...")
    
    np.random.seed(42)
    n_users = 1000
    n_books = 500
    
    # Train data
    train_data = []
    for i in range(5000):
        user_id = np.random.randint(1, n_users + 1)
        book_id = np.random.randint(1, n_books + 1)
        has_read = np.random.choice([0, 1], p=[0.3, 0.7])
        rating = np.random.uniform(5, 10) if has_read == 1 else 0
        year = np.random.randint(2018, 2024)
        month = np.random.randint(1, 13)
        day = np.random.randint(1, 29)
        timestamp = f"{year}-{month:02d}-{day:02d} {np.random.randint(0,24):02d}:{np.random.randint(0,60):02d}:{np.random.randint(0,60):02d}"
        
        train_data.append({
            'user_id': user_id,
            'book_id': book_id,
            'has_read': has_read,
            'rating': round(rating, 1),
            'timestamp': timestamp
        })
    
    train = pd.DataFrame(train_data)
    
    # Test data (без timestamp и rating)
    test_data = []
    test_users = np.random.choice(range(1, n_users + 1), 200, replace=False)
    for user_id in test_users:
        book_id = np.random.randint(1, n_books + 1)
        test_data.append({
            'user_id': user_id,
            'book_id': book_id
        })
    
    test = pd.DataFrame(test_data)
    
    # Books data
    books_data = []
    for i in range(1, n_books + 1):
        books_data.append({
            'book_id': i,
            'title': f'Book Title {i}',
            'author_id': np.random.randint(1, 101),
            'author_name': f'Author {np.random.randint(1, 101)}',
            'publication_year': np.random.randint(1950, 2023),
            'language': np.random.randint(1, 4),
            'avg_rating': round(np.random.uniform(6, 9), 2),
            'publisher': np.random.randint(1, 11)
        })
    
    books = pd.DataFrame(books_data)
    
    # Users data
    users_data = []
    for i in range(1, n_users + 1):
        users_data.append({
            'user_id': i,
            'gender': np.random.randint(1, 3),
            'age': np.random.randint(18, 70)
        })
    
    users = pd.DataFrame(users_data)
    
    # Genres data
    genres = pd.DataFrame({
        'genre_id': range(1, 11),
        'genre_name': [f'Genre_{i}' for i in range(1, 11)],
        'books_count': [np.random.randint(50, 200) for _ in range(10)]
    })
    
    # Book genres data
    book_genres_data = []
    for book_id in range(1, n_books + 1):
        n_genres = np.random.randint(1, 4)
        genres_for_book = np.random.choice(range(1, 11), n_genres, replace=False)
        for genre_id in genres_for_book:
            book_genres_data.append({
                'book_id': book_id,
                'genre_id': genre_id
            })
    
    book_genres = pd.DataFrame(book_genres_data)
    
    # Book descriptions data
    book_descriptions_data = []
    descriptions = [
        "Интересная книга о приключениях и путешествиях",
        "Роман о любви и отношениях в современном мире", 
        "Фантастическое произведение о будущем человечества",
        "Детективная история с неожиданной развязкой",
        "Исторический роман о важных событиях прошлого",
        "Научная литература о последних открытиях",
        "Биография известного человека",
        "Поэтический сборник современных авторов",
        "Учебное пособие для студентов",
        "Книга о саморазвитии и личностном росте"
    ]
    
    for book_id in range(1, n_books + 1):
        book_descriptions_data.append({
            'book_id': book_id,
            'description': np.random.choice(descriptions)
        })
    
    book_descriptions = pd.DataFrame(book_descriptions_data)
    
    return {
        'train': train,
        'test': test, 
        'books': books,
        'users': users,
        'genres': genres,
        'book_genres': book_genres,
        'book_descriptions': book_descriptions
    }

# ============================================================================
# ФУНКЦИИ ДЛЯ АНАЛИЗА ДАННЫХ И ОШИБОК
# ============================================================================

def analyze_data_characteristics(train_df, test_df, books_df, users_df):
    """Анализ характеристик данных"""
    
    print("\n" + "=" * 50)
    print("АНАЛИЗ ДАННЫХ")
    print("=" * 50)
    
    # Анализ train
    print("\n1. ОБУЧАЮЩАЯ ВЫБОРКА:")
    print(f"   Всего записей: {len(train_df):,}")
    print(f"   Уникальных пользователей: {train_df['user_id'].nunique():,}")
    print(f"   Уникальных книг: {train_df['book_id'].nunique():,}")
    
    has_read_stats = train_df['has_read'].value_counts()
    if 1 in has_read_stats.index:
        print(f"   Прочитано книг (has_read=1): {has_read_stats[1]:,} ({has_read_stats[1]/len(train_df)*100:.1f}%)")
    if 0 in has_read_stats.index:
        print(f"   В списке 'на прочтение' (has_read=0): {has_read_stats[0]:,} ({has_read_stats[0]/len(train_df)*100:.1f}%)")
    
    # Анализ рейтингов
    if 'rating' in train_df.columns:
        read_books = train_df[train_df['has_read'] == 1]
        if len(read_books) > 0:
            print(f"   Средний рейтинг прочитанных книг: {read_books['rating'].mean():.2f}")
            print(f"   Медианный рейтинг: {read_books['rating'].median():.2f}")
            print(f"   Стандартное отклонение: {read_books['rating'].std():.2f}")
    
    # Анализ test
    print("\n2. ТЕСТОВАЯ ВЫБОРКА:")
    print(f"   Всего записей: {len(test_df):,}")
    print(f"   Уникальных пользователей: {test_df['user_id'].nunique():,}")
    print(f"   Уникальных книг: {test_df['book_id'].nunique():,}")
    
    # Проверка пересечения пользователей
    train_users = set(train_df['user_id'].unique())
    test_users = set(test_df['user_id'].unique())
    common_users = train_users.intersection(test_users)
    print(f"\n3. ПЕРЕСЕЧЕНИЕ ПОЛЬЗОВАТЕЛЕЙ:")
    print(f"   Пользователей в train: {len(train_users):,}")
    print(f"   Пользователей в test: {len(test_users):,}")
    print(f"   Общих пользователей: {len(common_users):,} ({len(common_users)/len(test_users)*100:.1f}% от test)")
    
    # Анализ книг
    print("\n4. КНИГИ:")
    print(f"   Всего книг в books.csv: {len(books_df):,}")
    
    # Анализ пользователей
    print("\n5. ПОЛЬЗОВАТЕЛИ:")
    print(f"   Всего пользователей в users.csv: {len(users_df):,}")
    
    if 'gender' in users_df.columns:
        gender_stats = users_df['gender'].value_counts()
        print(f"   Мужчины (1): {gender_stats.get(1, 0):,}")
        print(f"   Женщины (2): {gender_stats.get(2, 0):,}")
    
    if 'age' in users_df.columns:
        print(f"   Средний возраст: {users_df['age'].mean():.1f}")
        print(f"   Медианный возраст: {users_df['age'].median():.1f}")

def analyze_temporal_patterns(train_df):
    """Анализ временных паттернов в данных"""
    
    if 'timestamp' not in train_df.columns:
        return
    
    print("\n" + "=" * 50)
    print("ВРЕМЕННОЙ АНАЛИЗ")
    print("=" * 50)
    
    train_df['timestamp_dt'] = pd.to_datetime(train_df['timestamp'])
    train_df['date'] = train_df['timestamp_dt'].dt.date
    train_df['month'] = train_df['timestamp_dt'].dt.month
    train_df['year'] = train_df['timestamp_dt'].dt.year
    
    # Временной диапазон
    min_date = train_df['timestamp_dt'].min()
    max_date = train_df['timestamp_dt'].max()
    print(f"   Временной диапазон: {min_date} — {max_date}")
    print(f"   Всего дней: {(max_date - min_date).days}")
    
    # Активность по месяцам
    monthly_activity = train_df.groupby(['year', 'month']).size()
    print(f"\n   Активность по месяцам:")
    for (year, month), count in monthly_activity.items():
        print(f"      {year}-{month:02d}: {count:,} записей")

def create_advanced_features(train_df, test_df, books_df, users_df, 
                            book_genres_df, book_descriptions_df):
    """Создание расширенных признаков с учетом специфики задачи"""
    
    print("\n" + "=" * 50)
    print("СОЗДАНИЕ ПРИЗНАКОВ")
    print("=" * 50)
    
    # ============================================================================
    # 1. ВРЕМЕННЫЕ ПРИЗНАКИ (особенно важны для этой задачи)
    # ============================================================================
    
    if 'timestamp' in train_df.columns:
        train_df['timestamp_dt'] = pd.to_datetime(train_df['timestamp'])
        
        # Временные признаки пользователя
        user_time_features = train_df.groupby('user_id')['timestamp_dt'].agg([
            'min', 'max', 'count'
        ]).reset_index()
        
        user_time_features.columns = ['user_id', 'user_first_interaction', 
                                      'user_last_interaction', 'user_total_interactions']
        
        user_time_features['user_activity_span_days'] = (
            user_time_features['user_last_interaction'] - 
            user_time_features['user_first_interaction']
        ).dt.days + 1
        
        user_time_features['user_avg_interactions_per_day'] = (
            user_time_features['user_total_interactions'] / 
            user_time_features['user_activity_span_days']
        ).replace([np.inf, -np.inf], 0).fillna(0)
        
        print("✓ Созданы временные признаки пользователей")
    else:
        user_time_features = pd.DataFrame()
        print("✗ Временные метки отсутствуют")
    
    # ============================================================================
    # 2. СТАТИСТИКИ ПОЛЬЗОВАТЕЛЕЙ (с учетом has_read=0)
    # ============================================================================
    
    # Статистики по прочитанным книгам
    user_read_stats = train_df[train_df['has_read'] == 1].groupby('user_id').agg({
        'rating': ['mean', 'std', 'count', 'min', 'max', 'median'],
        'book_id': 'nunique'
    }).reset_index()
    
    user_read_stats.columns = ['user_id', 'user_read_mean', 'user_read_std', 
                              'user_read_count', 'user_read_min', 'user_read_max',
                              'user_read_median', 'user_read_unique_books']
    
    # Статистики по книгам "на прочтение"
    user_wishlist_stats = train_df[train_df['has_read'] == 0].groupby('user_id').agg({
        'book_id': 'count'
    }).reset_index()
    user_wishlist_stats.columns = ['user_id', 'user_wishlist_count']
    
    # Объединяем статистики
    user_stats = pd.merge(
        user_read_stats, 
        user_wishlist_stats, 
        on='user_id', 
        how='outer'
    ).fillna(0)
    
    # Доля прочитанных книг
    user_stats['user_read_ratio'] = user_stats['user_read_count'] / (
        user_stats['user_read_count'] + user_stats['user_wishlist_count'] + 1e-10)
    
    # Строгость оценок (чем ниже средний рейтинг, тем строже пользователь)
    user_stats['user_strictness'] = 10 - user_stats['user_read_mean']
    
    # Заполняем NaN в пользовательских статистиках
    for col in ['user_read_std', 'user_read_median', 'user_strictness']:
        if col in user_stats.columns:
            user_stats[col] = user_stats[col].fillna(0)
    
    print("✓ Созданы пользовательские статистики")
    
    # ============================================================================
    # 3. СТАТИСТИКИ КНИГ
    # ============================================================================
    
    # Рейтинги книг только по прочитанным
    book_read_stats = train_df[train_df['has_read'] == 1].groupby('book_id').agg({
        'rating': ['mean', 'std', 'count', 'median'],
        'user_id': 'nunique'
    }).reset_index()
    
    book_read_stats.columns = ['book_id', 'book_read_mean', 'book_read_std',
                              'book_read_count', 'book_read_median', 'book_read_unique_users']
    
    # Популярность в вишлистах
    book_wishlist_stats = train_df[train_df['has_read'] == 0].groupby('book_id').agg({
        'user_id': 'count'
    }).reset_index()
    book_wishlist_stats.columns = ['book_id', 'book_wishlist_count']
    
    # Объединяем
    book_stats = pd.merge(
        book_read_stats,
        book_wishlist_stats,
        on='book_id',
        how='outer'
    ).fillna(0)
    
    # Общая популярность
    book_stats['book_total_interactions'] = (
        book_stats['book_read_count'] + book_stats['book_wishlist_count']
    )
    
    # Доля прочитанных от всех взаимодействий
    book_stats['book_read_ratio'] = book_stats['book_read_count'] / (
        book_stats['book_total_interactions'] + 1e-10)
    
    # Надежность оценки (больше оценок = надежнее)
    book_stats['book_rating_reliability'] = np.sqrt(book_stats['book_read_count'])
    
    # Заполняем NaN в книжных статистиках
    for col in ['book_read_std', 'book_read_median']:
        if col in book_stats.columns:
            book_stats[col] = book_stats[col].fillna(0)
    
    print("✓ Созданы книжные статистики")
    
    # ============================================================================
    # 4. ПРИЗНАКИ ИЗ МЕТАДАННЫХ КНИГ
    # ============================================================================
    
    books_features = books_df.copy()
    
    # Возраст книги
    current_year = datetime.now().year
    if 'publication_year' in books_features.columns:
        books_features['book_age'] = current_year - books_features['publication_year']
        books_features['book_age_group'] = pd.cut(
            books_features['book_age'],
            bins=[0, 5, 10, 20, 50, 100, 1000],
            labels=['новинка', 'современная', '10-20 лет', '20-50 лет', 'классика', 'антиквариат']
        )
        
        # One-hot encoding для age_group
        age_group_dummies = pd.get_dummies(books_features['book_age_group'], prefix='age_group')
        books_features = pd.concat([books_features, age_group_dummies], axis=1)
    
    # Жанровые признаки
    if not book_genres_df.empty and len(book_genres_df) > 0:
        try:
            # Количество жанров у книги
            book_genre_counts = book_genres_df.groupby('book_id').size().reset_index(name='book_genre_count')
            books_features = books_features.merge(book_genre_counts, on='book_id', how='left')
            
            # Популярные жанры книги
            if 'genre_id' in book_genres_df.columns:
                genre_popularity = book_genres_df.groupby('genre_id').size().reset_index(name='genre_popularity')
                book_genres_with_pop = book_genres_df.merge(genre_popularity, on='genre_id')
                
                # Для каждой книги берем самый популярный жанр
                book_main_genre = book_genres_with_pop.sort_values(
                    ['book_id', 'genre_popularity'], ascending=[True, False]
                ).drop_duplicates('book_id')[['book_id', 'genre_id']]
                book_main_genre.columns = ['book_id', 'main_genre_id']
                
                books_features = books_features.merge(book_main_genre, on='book_id', how='left')
        except Exception as e:
            print(f"✗ Ошибка при создании жанровых признаков: {e}")
    
    # Добавляем жанровые признаки по умолчанию, если они не созданы
    if 'book_genre_count' not in books_features.columns:
        books_features['book_genre_count'] = 1
    
    if 'main_genre_id' not in books_features.columns:
        books_features['main_genre_id'] = -1
    
    books_features['book_genre_count'] = books_features['book_genre_count'].fillna(1)
    books_features['main_genre_id'] = books_features['main_genre_id'].fillna(-1)
    
    print("✓ Созданы признаки из метаданных книг")
    
    # ============================================================================
    # 5. ДЕМОГРАФИЧЕСКИЕ ПРИЗНАКИ
    # ============================================================================
    
    user_demo_features = users_df.copy()
    
    if 'age' in user_demo_features.columns:
        # Возрастные группы
        user_demo_features['age_group'] = pd.cut(
            user_demo_features['age'],
            bins=[0, 18, 25, 35, 45, 55, 65, 100],
            labels=['<18', '18-25', '26-35', '36-45', '46-55', '56-65', '65+']
        )
        
        # One-hot encoding
        age_group_dummies = pd.get_dummies(user_demo_features['age_group'], prefix='age_group')
        user_demo_features = pd.concat([user_demo_features, age_group_dummies], axis=1)
    
    if 'gender' in user_demo_features.columns:
        gender_dummies = pd.get_dummies(user_demo_features['gender'], prefix='gender')
        user_demo_features = pd.concat([user_demo_features, gender_dummies], axis=1)
    
    print("✓ Созданы демографические признаки")
    
    # ============================================================================
    # 6. TF-IDF ПРИЗНАКИ ИЗ ОПИСАНИЙ
    # ============================================================================
    
    tfidf_df = pd.DataFrame()
    
    if (not book_descriptions_df.empty and len(book_descriptions_df) > 0 and 
        'description' in book_descriptions_df.columns):
        try:
            # Очистка описаний
            book_descriptions_df['description_clean'] = book_descriptions_df['description'].fillna('')
            
            # Проверяем, есть ли достаточное количество уникальных описаний
            unique_descriptions = book_descriptions_df['description_clean'].nunique()
            if unique_descriptions > 10:
                # TF-IDF векторизация
                tfidf = TfidfVectorizer(
                    max_features=50,
                    stop_words=['и', 'в', 'на', 'с', 'по', 'о', 'это', 'как', 'для', 'а', 'но', 'или'],
                    ngram_range=(1, 2),
                    min_df=2
                )
                
                tfidf_features = tfidf.fit_transform(book_descriptions_df['description_clean'])
                
                # Уменьшение размерности
                if tfidf_features.shape[1] > 5:
                    svd = TruncatedSVD(n_components=min(20, tfidf_features.shape[1] - 1), random_state=42)
                    tfidf_reduced = svd.fit_transform(tfidf_features)
                    
                    # Создание DataFrame
                    tfidf_columns = [f'tfidf_{i}' for i in range(tfidf_reduced.shape[1])]
                    tfidf_df = pd.DataFrame(tfidf_reduced, columns=tfidf_columns)
                    tfidf_df['book_id'] = book_descriptions_df['book_id'].values
                    
                    print("✓ Созданы TF-IDF признаки")
                else:
                    print("✗ Слишком мало признаков для TF-IDF")
            else:
                print("✗ Недостаточно уникальных описаний для TF-IDF")
        except Exception as e:
            print(f"✗ Ошибка при создании TF-IDF признаков: {e}")
    else:
        print("✗ TF-IDF признаки не созданы - отсутствуют описания")
    
    # ============================================================================
    # 7. СЛОЖНЫЕ ВЗАИМОДЕЙСТВИЯ
    # ============================================================================
    
    # Для каждого пользователя: средний рейтинг автора
    if 'author_id' in books_df.columns:
        try:
            # Объединяем train с информацией об авторе
            train_with_author = train_df[train_df['has_read'] == 1].merge(
                books_df[['book_id', 'author_id']], on='book_id', how='inner'
            )
            
            if len(train_with_author) > 0:
                # Средний рейтинг пользователя по авторам
                user_author_stats = train_with_author.groupby(['user_id', 'author_id'])['rating'].mean().reset_index()
                user_author_pref = user_author_stats.groupby('user_id')['rating'].agg(['mean', 'std']).reset_index()
                user_author_pref.columns = ['user_id', 'user_author_mean', 'user_author_std']
                
                user_stats = user_stats.merge(user_author_pref, on='user_id', how='left')
                
                print("✓ Созданы признаки взаимодействия с авторами")
        except Exception as e:
            print(f"✗ Ошибка при создании признаков авторов: {e}")
    
    # ============================================================================
    # 8. ПРИЗНАКИ ДЛЯ ПОСЛЕДНЕГО ВЗАИМОДЕЙСТВИЯ (важно для теста!)
    # ============================================================================
    
    if 'timestamp_dt' in train_df.columns:
        try:
            # Находим последнее взаимодействие для каждого пользователя в train
            last_interactions = train_df.sort_values('timestamp_dt').groupby('user_id').last().reset_index()
            
            # Признаки последнего взаимодействия
            last_interaction_features = last_interactions[['user_id', 'book_id', 'rating']]
            last_interaction_features.columns = ['user_id', 'last_book_id', 'last_rating']
            
            # Время с последнего взаимодействия (для теста будет 0)
            last_date = train_df['timestamp_dt'].max()
            last_interactions['days_since_last_interaction'] = (
                last_date - last_interactions['timestamp_dt']
            ).dt.days
            
            last_interaction_features['days_since_last_interaction'] = last_interactions['days_since_last_interaction']
            
            user_stats = user_stats.merge(last_interaction_features, on='user_id', how='left')
            
            print("✓ Созданы признаки последнего взаимодействия")
        except Exception as e:
            print(f"✗ Ошибка при создании признаков последнего взаимодействия: {e}")
    
    # ============================================================================
    # ФИНАЛЬНОЕ ОБЪЕДИНЕНИЕ ПРИЗНАКОВ
    # ============================================================================
    
    # Для train данных
    train_features = train_df[train_df['has_read'] == 1].copy()
    
    # Объединяем все признаки с проверками
    train_features = train_features.merge(user_stats, on='user_id', how='left')
    train_features = train_features.merge(book_stats, on='book_id', how='left')
    train_features = train_features.merge(books_features, on='book_id', how='left')
    train_features = train_features.merge(user_demo_features, on='user_id', how='left')
    
    if not tfidf_df.empty:
        train_features = train_features.merge(tfidf_df, on='book_id', how='left')
    
    if not user_time_features.empty:
        train_features = train_features.merge(user_time_features, on='user_id', how='left')
    
    # Для test данных
    test_features = test_df.copy()
    
    # Объединяем все признаки (аналогично train)
    test_features = test_features.merge(user_stats, on='user_id', how='left')
    test_features = test_features.merge(book_stats, on='book_id', how='left')
    test_features = test_features.merge(books_features, on='book_id', how='left')
    test_features = test_features.merge(user_demo_features, on='user_id', how='left')
    
    if not tfidf_df.empty:
        test_features = test_features.merge(tfidf_df, on='book_id', how='left')
    
    if not user_time_features.empty:
        test_features = test_features.merge(user_time_features, on='user_id', how='left')
    
    # Заполняем пропуски
    print("\nЗаполнение пропусков...")
    
    for df in [train_features, test_features]:
        for col in df.columns:
            if col not in ['user_id', 'book_id', 'rating', 'has_read', 'timestamp', 
                          'timestamp_dt', 'date', 'month', 'year']:
                if df[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
                    # Для числовых признаков используем медиану
                    if df[col].notna().sum() > 0:
                        df[col] = df[col].fillna(df[col].median())
                    else:
                        df[col] = df[col].fillna(0)
                elif df[col].dtype == 'object':
                    # Для категориальных признаков используем моду
                    if df[col].notna().sum() > 0:
                        df[col] = df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 'unknown')
                    else:
                        df[col] = df[col].fillna('unknown')
    
    print(f"\n✓ Финальные размеры:")
    print(f"  Train features: {train_features.shape}")
    print(f"  Test features: {test_features.shape}")
    
    # Проверяем наличие обязательных колонок
    required_cols = ['user_id', 'book_id', 'rating']
    for col in required_cols:
        if col not in train_features.columns:
            print(f"✗ ВАЖНО: Отсутствует обязательная колонка {col} в train_features!")
    
    return train_features, test_features, user_stats, book_stats
    
def main():
    print("=" * 70)
    print("АНАЛИЗ ЗАДАЧИ: ПРЕДСКАЗАНИЕ РЕЙТИНГОВ КНИГ")
    print("=" * 70)
    print("Особенности задачи:")
    print("1. Временное разделение: Train (chunk 1) → Test (chunk 2)")
    print("2. В тесте: ОДНА последняя книга для каждого пользователя")
    print("3. Только 'теплые' пользователи с историей")
    print("4. Данные has_read=0 могут быть полезны для обучения")
    print("5. Метрика: RMSE на последнем взаимодействии")
    print("=" * 70)
    
    try:
        # Загрузка данных
        data = load_and_validate_data()
        
        if len(data) < 4:
            print("Недостаточно данных, создаем демо-данные...")
            data = create_demo_data()
        
        # Извлекаем данные
        train = data['train']
        test = data['test']
        books = data['books']
        users = data['users']
        genres = data.get('genres', pd.DataFrame())
        book_genres = data.get('book_genres', pd.DataFrame())
        book_descriptions = data.get('book_descriptions', pd.DataFrame())
        
        # Проверяем обязательные колонки
        required_train_cols = ['user_id', 'book_id', 'has_read']
        for col in required_train_cols:
            if col not in train.columns:
                print(f"✗ ВАЖНО: Отсутствует обязательная колонка {col} в train")
                # Создаем демо-значения
                if col == 'has_read':
                    train[col] = 1  # Все книги прочитаны
        
        if 'rating' not in train.columns:
            print("✗ Отсутствует колонка rating в train, создаем демо-рейтинги")
            train['rating'] = np.random.uniform(5, 10, len(train))
        
        # Анализ данных
        analyze_data_characteristics(train, test, books, users)
        analyze_temporal_patterns(train)
        
        # Создание признаков
        print("\nСоздание признаков...")
        train_features, test_features, user_stats, book_stats = create_advanced_features(
            train, test, books, users, book_genres, book_descriptions
        )
        
        # Проверяем, что есть данные для обучения
        if len(train_features) == 0:
            print("✗ ОШИБКА: Нет данных для обучения!")
            return None
        
        # Определение признаков для обучения
        exclude_columns = ['user_id', 'book_id', 'rating', 'has_read', 'timestamp', 
                          'timestamp_dt', 'date', 'month', 'year', 'is_last_interaction',
                          'last_book_id', 'last_rating', 'last_timestamp']
        
        feature_columns = [col for col in train_features.columns 
                          if col not in exclude_columns]
        
        print(f"\nИспользуется {len(feature_columns)} признаков")
        
        # Подготовка данных
        X = train_features[feature_columns]
        y = train_features['rating']
        
        # Проверяем test_features
        if len(test_features) == 0:
            print("✗ ОШИБКА: Нет данных для теста!")
            return None
        
        # Проверяем наличие всех признаков в тесте
        missing_in_test = [col for col in feature_columns if col not in test_features.columns]
        if missing_in_test:
            print(f"✗ В тесте отсутствуют признаки: {missing_in_test[:10]}")
            # Добавляем недостающие признаки с нулевыми значениями
            for col in missing_in_test:
                test_features[col] = 0
        
        X_test = test_features[feature_columns]
        
        # Временное разделение для валидации
        if 'timestamp_dt' in train_features.columns:
            try:
                # Сортируем по времени
                train_features = train_features.sort_values('timestamp_dt')
                
                # Используем временное разделение
                split_idx = int(len(train_features) * 0.8)
                X_train = X.iloc[:split_idx]
                X_val = X.iloc[split_idx:]
                y_train = y.iloc[:split_idx]
                y_val = y.iloc[split_idx:]
                
                print(f"Временное разделение: Train до {train_features.iloc[split_idx]['timestamp_dt']}")
            except Exception as e:
                print(f"✗ Ошибка временного разделения: {e}, используем случайное разделение")
                X_train, X_val, y_train, y_val = train_test_split(
                    X, y, test_size=0.2, random_state=42
                )
        else:
            # Обычное случайное разделение
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
        
        print(f"\nРазмеры данных:")
        print(f"  Train: {X_train.shape}")
        print(f"  Val: {X_val.shape}")
        print(f"  Test: {X_test.shape}")
        
        # Обучение моделей
        print("\n" + "=" * 60)
        print("ОБУЧЕНИЕ МОДЕЛЕЙ")
        print("=" * 60)
        
        models = {}
        
        # 1. Random Forest
        print("\n1. Random Forest...")
        try:
            rf_model = RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
            rf_model.fit(X_train, y_train)
            models['Random Forest'] = rf_model
            print("✓ Random Forest обучен")
        except Exception as e:
            print(f"✗ Ошибка обучения Random Forest: {e}")
        
        # 2. Gradient Boosting
        print("2. Gradient Boosting...")
        try:
            gb_model = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )
            gb_model.fit(X_train, y_train)
            models['Gradient Boosting'] = gb_model
            print("✓ Gradient Boosting обучен")
        except Exception as e:
            print(f"✗ Ошибка обучения Gradient Boosting: {e}")
        
        # Проверяем, что есть хотя бы одна модель
        if len(models) == 0:
            print("✗ НЕ УДАЛОСЬ ОБУЧИТЬ НИ ОДНУ МОДЕЛЬ!")
            print("Используем простое среднее...")
            # Создаем простую модель на основе средних
            class SimpleModel:
                def __init__(self, user_stats, book_stats):
                    self.user_stats = user_stats
                    self.book_stats = book_stats
                
                def predict(self, X):
                    predictions = []
                    for idx in range(len(X)):
                        # Простое предсказание на основе средних
                        user_mean = 7.0
                        book_mean = 7.0
                        predictions.append((user_mean + book_mean) / 2)
                    return np.array(predictions)
            
            simple_model = SimpleModel(user_stats, book_stats)
            models['Simple Model'] = simple_model
        
        # Оценка моделей
        print("\n" + "=" * 60)
        print("ОЦЕНКА МОДЕЛЕЙ")
        print("=" * 60)
        
        model_performance = {}
        for name, model in models.items():
            print(f"\n{name}:")
            
            try:
                y_pred = model.predict(X_val)
                
                mse = mean_squared_error(y_val, y_pred)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(y_val, y_pred)
                r2 = r2_score(y_val, y_pred)
                
                print(f"  MSE:  {mse:.4f}")
                print(f"  RMSE: {rmse:.4f}")
                print(f"  MAE:  {mae:.4f}")
                print(f"  R²:   {r2:.4f}")
                
                model_performance[name] = {
                    'model': model,
                    'mse': mse,
                    'rmse': rmse,
                    'mae': mae,
                    'r2': r2,
                    'predictions': y_pred
                }
            except Exception as e:
                print(f"✗ Ошибка оценки модели {name}: {e}")
        
        if len(model_performance) == 0:
            print("✗ НЕ УДАЛОСЬ ОЦЕНИТЬ НИ ОДНУ МОДЕЛЬ!")
            return None
        
        # Выбираем лучшую модель
        best_model_name = min(model_performance, key=lambda x: model_performance[x]['rmse'])
        best_model = model_performance[best_model_name]['model']
        
        print(f"\n✓ Лучшая модель: {best_model_name} (RMSE: {model_performance[best_model_name]['rmse']:.4f})")
        
        # Финальные предсказания
        print("\n" + "=" * 60)
        print("ФИНАЛЬНЫЕ ПРЕДСКАЗАНИЯ")
        print("=" * 60)
        
        try:
            # Обучение на всех данных
            print(f"Обучение финальной модели ({best_model_name}) на всех данных...")
            
            if hasattr(best_model, 'fit'):
                best_model.fit(X, y)
            
            # Предсказания для теста
            print("Создание предсказаний для тестовой выборки...")
            test_predictions = best_model.predict(X_test)
            
            # Постобработка предсказаний
            test_predictions = np.clip(test_predictions, 0, 10)
            
            print(f"\nСтатистика предсказаний:")
            print(f"  Минимум:    {test_predictions.min():.4f}")
            print(f"  Максимум:   {test_predictions.max():.4f}")
            print(f"  Среднее:    {test_predictions.mean():.4f}")
            print(f"  Медиана:    {np.median(test_predictions):.4f}")
            
            # Создание submission файла
            submission = test[['user_id', 'book_id']].copy()
            submission['rating_predict'] = test_predictions
            
            # Сохранение результатов
            submission_file = 'final_submission.csv'
            submission.to_csv(submission_file, index=False)
            
            print(f"\n✓ Файл решения сохранен: {submission_file}")
            print(f"✓ Размер файла: {submission.shape}")
            
            return {
                'best_model': best_model_name,
                'best_rmse': model_performance[best_model_name]['rmse'],
                'submission_file': submission_file
            }
            
        except Exception as e:
            print(f"✗ Ошибка при создании предсказаний: {e}")
            return None
            
    except Exception as e:
        print(f"✗ КРИТИЧЕСКАЯ ОШИБКА: {e}")
        import traceback
        traceback.print_exc()
        return None
        
# Запуск основного процесса
if __name__ == "__main__":
    results = main()
    
    if results:
        print("\n" + "=" * 70)
        print("УСПЕШНО ЗАВЕРШЕНО!")
        print("=" * 70)
        print(f"Лучшая модель: {results['best_model']}")
        print(f"RMSE: {results['best_rmse']:.4f}")
        print(f"Файл решения: {results['submission_file']}")
    else:
        print("\n" + "=" * 70)
        print("ВЫПОЛНЕНИЕ ЗАВЕРШЕНО С ОШИБКАМИ")
        print("=" * 70)