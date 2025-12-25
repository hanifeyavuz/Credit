#kütüphaneler
import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

#grafik stil
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    try:
        plt.style.use('seaborn-darkgrid')
    except:
        plt.style.use('ggplot')
sns.set_palette("husl")

#csvleri al
application_train = pd.read_csv('application_train.csv')
bureau = pd.read_csv('bureau.csv')
bureau_balance = pd.read_csv('bureau_balance.csv')

#csvlerin büyüklüğü
print(f"application_train: {application_train.shape}")
print(f"bureau: {bureau.shape}")
print(f"bureau_balance: {bureau_balance.shape}")

#sayısal sütunları numeric al ve gereksizleri çıkar
bureau_numeric = bureau.select_dtypes(include=[np.number]).columns.tolist()
bureau_numeric = [col for col in bureau_numeric if col not in ['SK_ID_CURR', 'SK_ID_BUREAU']]

#kişinin tüm eski kredilerdeki bilgilerini çıkar
bureau_agg = {}
for col in bureau_numeric:
    bureau_agg[f'bureau_{col}_mean'] = bureau.groupby('SK_ID_CURR')[col].mean()
    bureau_agg[f'bureau_{col}_max'] = bureau.groupby('SK_ID_CURR')[col].max()
    bureau_agg[f'bureau_{col}_min'] = bureau.groupby('SK_ID_CURR')[col].min()
    bureau_agg[f'bureau_{col}_sum'] = bureau.groupby('SK_ID_CURR')[col].sum()
    bureau_agg[f'bureau_{col}_std'] = bureau.groupby('SK_ID_CURR')[col].std()

#dataframe yap uzunluğu yaz
bureau_features = pd.DataFrame(bureau_agg)
bureau_features.reset_index(inplace=True)
print(f"{len(bureau_features.columns) - 1} bureau aggregation features")


# notlandırmasını yap status maple
status_mapping = {
    'C': 6,  
    'X': 5,  
    '0': 0,  
    '1': 1,
    '2': 2,
    '3': 3,
    '4': 4,
    '5': 5   
}

#status mape at boşları 3le doldur
bureau_balance['STATUS_SCORE'] = bureau_balance['STATUS'].map(status_mapping)
bureau_balance['STATUS_SCORE'] = bureau_balance['STATUS_SCORE'].fillna(3)  

# aynı krediyi aylara göre sırala
bureau_balance = bureau_balance.sort_values(['SK_ID_BUREAU', 'MONTHS_BALANCE'])


# kredi başına hesaplamaları grupla
bb_agg = bureau_balance.groupby('SK_ID_BUREAU').agg({
    'STATUS_SCORE': ['mean', 'max', 'sum', 'count'],
    'MONTHS_BALANCE': ['min', 'max', 'count']
}).reset_index()

# isimleri toparla
bb_agg.columns = ['SK_ID_BUREAU', 'bb_status_score_mean', 'bb_status_score_max', 
                  'bb_status_score_sum', 'bb_status_score_count',
                  'bb_months_balance_min', 'bb_months_balance_max', 'bb_months_balance_count']

bb_grouped = bureau_balance.groupby('SK_ID_BUREAU')

# status score artıyor mu kontrolüne başlangıç hazırlığı
n_per_group = bb_grouped.size()  
sum_x = bb_grouped['MONTHS_BALANCE'].sum()  
sum_y = bb_grouped['STATUS_SCORE'].sum()  

bureau_balance['xy'] = bureau_balance['MONTHS_BALANCE'] * bureau_balance['STATUS_SCORE']
bureau_balance['x2'] = bureau_balance['MONTHS_BALANCE'] ** 2

sum_xy = bb_grouped['xy'].sum()  # Σ(xy)
sum_x2 = bb_grouped['x2'].sum()  # Σ(x²)

# slope hesaplaması
denominator = n_per_group * sum_x2 - sum_x * sum_x
numerator = n_per_group * sum_xy - sum_x * sum_y

# defaultları 0 yap
slope_values = np.where(
    (n_per_group > 1) & (np.abs(denominator) > 1e-10),
    numerator / denominator,
    0.0
)

# slope u dataframe yap
slope_df = pd.DataFrame({
    'SK_ID_BUREAU': n_per_group.index,
    'bb_status_score_trend_slope': slope_values
})


bureau_balance = bureau_balance.drop(['xy', 'x2'], axis=1)

# slope dfini agg e ekle
bb_agg = bb_agg.merge(slope_df, on='SK_ID_BUREAU', how='left')
bb_agg['bb_status_score_trend_slope'] = bb_agg['bb_status_score_trend_slope'].fillna(0.0)

# müşteriye bağla
bb_agg = bb_agg.merge(bureau[['SK_ID_BUREAU', 'SK_ID_CURR']].drop_duplicates(), 
                      on='SK_ID_BUREAU', how='left')

# boşları sil
bb_agg = bb_agg[bb_agg['SK_ID_CURR'].notna()]

# kişi bazında grupla ve özellikleri çıkar
bb_numeric_cols = [col for col in bb_agg.columns if col not in ['SK_ID_BUREAU', 'SK_ID_CURR']]
bb_features_dict = {}

for col in bb_numeric_cols:
    bb_features_dict[f'{col}_mean'] = bb_agg.groupby('SK_ID_CURR')[col].mean()
    bb_features_dict[f'{col}_max'] = bb_agg.groupby('SK_ID_CURR')[col].max()
    bb_features_dict[f'{col}_min'] = bb_agg.groupby('SK_ID_CURR')[col].min()
    bb_features_dict[f'{col}_sum'] = bb_agg.groupby('SK_ID_CURR')[col].sum()
    bb_features_dict[f'{col}_std'] = bb_agg.groupby('SK_ID_CURR')[col].std()

#uzunluğunu yaz
bb_features = pd.DataFrame(bb_features_dict)
bb_features.reset_index(inplace=True)
print(f"{len(bb_features.columns) - 1} bureau_balance aggregation features")

# bureau il bb yi datada merge le
data = application_train.merge(bureau_features, on='SK_ID_CURR', how='left')
data = data.merge(bb_features, on='SK_ID_CURR', how='left')

print(f"Final dataset shape: {data.shape}")
print(f"Total features: {data.shape[1] - 2}")  

# targetla id ayır tüm girdiler bir yerde
y = data['TARGET'].copy()
sk_id_curr = data['SK_ID_CURR'].copy()
data = data.drop(['TARGET', 'SK_ID_CURR'], axis=1)

#categorik olanları bul ve uzunluğu yaz
categorical_cols = data.select_dtypes(include=['object']).columns.tolist()
print(f"Categorical columns: {len(categorical_cols)}")

# ordinal encode etme
if len(categorical_cols) > 0:
    encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    data[categorical_cols] = encoder.fit_transform(data[categorical_cols])

# numericleri bul
numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

# numericlerin eksik değerleri medyana sabitle
imputer = SimpleImputer(strategy='median')
data[numeric_cols] = imputer.fit_transform(data[numeric_cols])
data[numeric_cols] = pd.DataFrame(data[numeric_cols], columns=numeric_cols)

# PCA16 embedding kısım
pca = PCA(n_components=16, random_state=42)
pca_features = pca.fit_transform(data[numeric_cols])
pca_df = pd.DataFrame(
    pca_features,
    columns=[f'PCA_{i+1}' for i in range(16)]
)

# datayı pca uygula ve son halinin uzunluk yaz
data = pd.concat([data, pca_df], axis=1)
print(f"Added 16 PCA features")
print(f"Final feature count: {data.shape[1]}")

# data modele hazırlık
X = data.values
y = y.values

# KFold ayarlama
n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

# oof:out of fold auc liste
oof_predictions = np.zeros(len(X))
fold_aucs = []

# LightGBM için parametreler
params = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.9,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1,
    'random_state': 42
}

print(f"Cross-Validation ({n_splits} folds):")

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    
    # LightGBM için datasetleri
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    # modeli lgb ile eğitme, train valid ayır, overfit için önlem
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'valid'],
        callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(0)]
    )
    
    # tahminleri al oof için kaydet
    val_pred = model.predict(X_val, num_iteration=model.best_iteration)
    oof_predictions[val_idx] = val_pred
    
    # auc hesaplama karşılaştırma için
    from sklearn.metrics import roc_auc_score
    fold_auc = roc_auc_score(y_val, val_pred)
    fold_aucs.append(fold_auc)
    
    print(f"Fold {fold}: AUC = {fold_auc:.6f}")

# son auc için mean hesaplama
cv_auc = np.mean(fold_aucs)
print(f"CV AUC: {cv_auc:.6f}")

# SHAP için tüm datayla eğitim
train_data_full = lgb.Dataset(X, label=y)
final_model = lgb.train(
    params,
    train_data_full,
    num_boost_round=1000,
    valid_sets=[train_data_full],
    valid_names=['train'],
    callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(0)]
)

# shap için random veri topla
sample_size = min(1000, len(X))
np.random.seed(42)
sample_idx = np.random.choice(len(X), sample_size, replace=False)
X_sample = X[sample_idx]

# explainer ayarlaması ve hesaplaması
explainer = shap.TreeExplainer(final_model)
shap_values = explainer.shap_values(X_sample)

# pozitif olanı seç
if isinstance(shap_values, list):
    shap_values_plot = shap_values[1]
else:
    shap_values_plot = shap_values

# shapta feature önem grafiği
shap_importance = np.abs(shap_values_plot).mean(0)
feature_importance_df = pd.DataFrame({
    'feature': data.columns,
    'importance': shap_importance
}).sort_values('importance', ascending=False).head(20)

plt.figure(figsize=(10, 8))
plt.barh(range(len(feature_importance_df)), feature_importance_df['importance'], color='steelblue')
plt.yticks(range(len(feature_importance_df)), feature_importance_df['feature'])
plt.xlabel('Mean |SHAP Value|', fontsize=12, fontweight='bold')
plt.title('Feature Importance Based on SHAP Values', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
plt.close()


# SHAP summary grafiği 
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values_plot, X_sample, feature_names=data.columns, show=False, max_display=30)
plt.tight_layout()
plt.show()
plt.close()

#tahmin df oluştur kaydet
predictions_df = pd.DataFrame({
    'SK_ID_CURR': sk_id_curr,
    'TARGET': y,
    'P_DEFAULT': oof_predictions
})

predictions_df.to_csv('predictions_train.csv', index=False)
print(f"Predictions shape: {predictions_df.shape}")

#Distribution of predicted grafiği ve dağılımları
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.hist(predictions_df[predictions_df['TARGET'] == 0]['P_DEFAULT'], 
         bins=50, alpha=0.7, label='Will Repay (TARGET=0)', color='green', density=True)
plt.hist(predictions_df[predictions_df['TARGET'] == 1]['P_DEFAULT'], 
         bins=50, alpha=0.7, label='Default Risk (TARGET=1)', color='red', density=True)
plt.xlabel('Predicted Default Probability (P_DEFAULT)', fontsize=11, fontweight='bold')
plt.ylabel('Density', fontsize=11, fontweight='bold')
plt.title('Distribution by Actual Target', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.hist(predictions_df['P_DEFAULT'], bins=50, color='steelblue', edgecolor='black', alpha=0.7)
plt.xlabel('Predicted Default Probability (P_DEFAULT)', fontsize=11, fontweight='bold')
plt.ylabel('Frequency', fontsize=11, fontweight='bold')
plt.title('Overall Distribution', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3)

plt.suptitle('Distribution of Predicted Default Probabilities', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()
plt.close()

# ROC curve grafiği
fpr, tpr, thresholds = roc_curve(y, oof_predictions)
roc_auc = roc_auc_score(y, oof_predictions)

plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, color='darkorange', lw=2, 
         label=f'ROC Curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier (AUC = 0.5000)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
plt.title('ROC Curve for Credit Default Prediction', fontsize=14, fontweight='bold')
plt.legend(loc="lower right", fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
plt.close()
print(f"ROC AUC: {roc_auc:.6f}")

print(f"Final CV AUC: {cv_auc:.6f}")
