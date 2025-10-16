#resume screener
import os
import re 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

with open('C:/Users/aadil/OneDrive/Desktop/Python Projects/Sentiment Analysis/job_description.txt','r',encoding='utf-8') as f:
    job_description=f.read()
resume_dir="C:/Users/aadil/OneDrive/Desktop/Python Projects/Sentiment Analysis/resumes"
resumes=[]
resumes_names=[]

for filename in os.listdir(resume_dir):
    if filename.endswith('.txt'):
        with open(os.path.join(resume_dir,filename),'r',encoding='utf-8') as file:
            content=file.read()
            resumes.append(content)
            resumes_names.append(filename)
def clean_text(text):
    text=text.lower()
    text=re.sub(r'[^\w\s]','',text)
    text=re.sub(r'\d+','',text)
    return text
job_description_cleaned=clean_text(job_description)
resumes_cleaned=[clean_text(resume) for resume in resumes]
documents=[job_description_cleaned]+resumes_cleaned
vectorizer=TfidfVectorizer(stop_words='english')
vectors=vectorizer.fit_transform(documents)
job_vector=vectors[0]
resume_vector=vectors[1:]
similarity_scores=cosine_similarity(job_vector,resume_vector).flatten()
rank_resumes=sorted(zip(resumes_names,similarity_scores),key=lambda x:x[1],reverse=True)
print('\n top mathing resumes')
for i,(name,score) in enumerate(rank_resumes):
    print(f'{i+1}.{name}-matched score:{score*100:.2f}%')