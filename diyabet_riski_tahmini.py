#import libraries   GEREKLİ KÜTÜPHANELERİN İMPORT EDİLMESİ

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold,cross_val_score,GridSearchCV
from sklearn.metrics import classification_report,confusion_matrix

# alttakiler makine öğrenmesi yaparken kullanacğımız kütüphaneler hepsi akine öğrenmesi kütüphaneleridir.
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import AdaBoostClassifier,GradientBoostingClassifier,RandomForestClassifier

import warnings
warnings.filterwarnings("ignore")

#import data and EDA VERİNİN YÜKLENMESİ VE ANALİZİ 


#loading data
df=pd.read_csv("diabetes.csv")
df_name=df.columns

df.info()  # sütun isimleri(türkçe karakterler,boşluk,büyük küçük farkı)
 # burda veriyi görüntülerken yüklerken nerelere dikkat etmemiz gereektiğini söylüyor 
# sample sayısı ve kayıp veri peoblemi 
# veri tipleri mesela age string olsaydı problemdi

describe=df.describe()  # elimizdeki sayısal sütunlar için özet istatistikleri verir.

sns.pairplot(df,hue="Outcome")
plt.show()

# korelasyonu gözle anlayamayacağımız için şimdi korelasyon analizi yapıczaz
def plot_correlation_heatmap(df):
    corr_matrix=df.corr()
    plt.figure(figsize=(10,8))
    sns.heatmap(corr_matrix,annot=True,cmap="coolwarm",fmt=".2f",linewidths=0.5) # sebaorn kütüphanesinin heatmapi korelasyon sonuçlarını görselleştirmek için iyi bit maptir
    plt.title("correlation of features")           
    plt.show()


plot_correlation_heatmap(df)



#outlier detection normal dışı verilerin tespiti 

def detect_outliers_iqr(df):
    outlier_indices=[]
    outliers_df=pd.DataFrame()
    for col in df.select_dtypes(include=["float64","int64"]).columns:
        
        Q1=df[col].quantile(0.25)  # ilk çeyrek
        Q3=df[col].quantile(0.75)  # 3.çeyrek
        
        IQR=Q3-Q1   #interquartile range
        lower_bound=Q1 - 1.5*IQR
        upper_bound=Q3 + 1.5*IQR
        outliers_in_col=df[(df[col]< lower_bound) | (df[col]> upper_bound)]
        outlier_indices.extend(outliers_in_col.index)
        outliers_df=pd.concat([outliers_df,outliers_in_col],axis=0)

    # remove duplicate indicies

    outlier_indices=list(set(outlier_indices))
    
    # remove duplicate rows in the outliers dataframe
    outliers_df=outliers_df.drop_duplicates()
    
    return outliers_df,outlier_indices

outliers_df,outlier_indices=detect_outliers_iqr(df)

# remove outliers from the dataframe

df_cleaned=df.drop(outlier_indices).reset_index(drop=True)


#train test split (ssklearn kullanarak bunu kullandık)

x=df_cleaned.drop(["Outcome"],axis=1)
y=df_cleaned["Outcome"]


x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.25,random_state=42)   #sklearn’in train_test_split fonksiyonunu

# model yanlış eğitim yapmasın diye sonuçları değişkenlerin olduğu veriden çıkardık ayrı bir dosyaya attık



#standatizaysyon

scaler=StandardScaler()

x_train_scaled=scaler.fit_transform(x_train)   # bu kodla x_train yani eğitim verisini standarize etmiş olduk.

x_test_scaled=scaler.transform(x_test)



#model traiinnin and evalotion


"""
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import AdaBoostClassifier,GradientBoostingClassifier,RandomForestClassifier
 bu modellerin hepsini kullanıcaz sonrada bunların sonuçlarını karşılaştırıccaz
"""
"""
böyle yapmamızın sebebi Farklı sınıflandırma algoritmalarını tek bir listede toplamak.

Böylece her birini tek tek çağırıp eğitmek/test etmek yerine, otomatik döngüyle denemek mümkün olur.
 bu algoritmalarla listeyi döngüye sokarak her birini eğitip test edicez

"""

def getBasedModel():
    basedModels=[]
    basedModels.append(("LR",LogisticRegression()))
    basedModels.append(("DT",DecisionTreeClassifier()))
    basedModels.append(("KNN",KNeighborsClassifier()))
    basedModels.append(("NB",GaussianNB()))
    basedModels.append(("SVM", SVC()))
    basedModels.append(("AdaB",AdaBoostClassifier()))
    basedModels.append(("GBM",GradientBoostingClassifier()))
    basedModels.append(("RF",RandomForestClassifier()))
    
    return basedModels


def baseModelsTraining(x_train,y_train,models):
    results=[]
    names=[]
    
    for name,model in models:
        kfold=KFold(n_splits=10)
        cv_results=cross_val_score(model,x_train,y_train,cv=kfold,scoring="accuracy")
        
        results.append(cv_results)
        names.append(name)
        print(f"{name}: accuracy:{cv_results.mean()}, std:{cv_results.std()}")
    
    return names,results

def plot_box(names,results):
    df=pd.DataFrame({names[i]: results[i] for i in range(len(names))})
    plt.figure(figsize=(12,8))
    sns.boxplot(data=df)
    plt.title("Model Accuracy")
    plt.ylabel("Accuracy")
    plt.show()
models=getBasedModel()

names,results=baseModelsTraining(x_train,y_train,models)
plot_box(names, results)  # bize bir şey döndürmediği için return etmedik




#hyperparameter tuning hiperparametrelerin optimize edilmesibaşarıyı arttıma işlemi


# en düşük doğruluk oranını DecisionTreeClassifier  modelinde elde ettiğimiz için optimize işlemini bunun üzerinde yapıcaz ki daha net bir şekilde sonuucu görebilelim

#DT hypermereter set  tuning

param_grid={
    "criterion":["gini","entropy"],
    "max_depth":[10,20,30,40,50],
    "min_samples_split":[2,5,10],
    "min_samples_leaf":[1,2,4]}

dt=DecisionTreeClassifier()

# grid search cross_validation(cv)
grid_search=GridSearchCV(estimator=dt, param_grid=param_grid, cv=5, scoring="accuracy")
# GridSearchCV şu şekilde çalışıyor:
#Her parametre kombinasyonunu alıyor → 5 katlı CV ile test ediyor → sonuçları karşılaştırıyor → en iyi parametreyi seçiyor.
# Training 

grid_search.fit(x_train,y_train)

print("en iyi parametreleri:", grid_search.best_params_)

best_dt_model=grid_search.best_estimator_

y_pred=best_dt_model.predict(x_test)  # predict en iyi model ile test verisini tahmin eder 

print("Confusion Matrix")
print(confusion_matrix(y_test,y_pred))



print("classification_report")
print(classification_report(y_test,y_pred))
#Confusion Matrix = Kaç tane doğru/yanlış tahmin yapıldığını ham tablo halinde gösterir.

#Classification Report = Bu tabloyu daha anlaşılır hale getirip precision, recall, f1-score, accuracy gibi metrikler verir.


#model testing with real data


"""
Şimdi optimizse ettiğimiz dt modeli üzerinde gerçek hayat örneği verip modelimizi test edicez.
"""

new_data=np.array([[6,149,72,35,0,34.6,0.627,51]])  # özelliklere görer veri örneği verdik

new_prediction=best_dt_model.predict(new_data)


















