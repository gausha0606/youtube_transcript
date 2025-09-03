from youtube_transcript_api import YouTubeTranscriptApi
from langchain.text_splitter import RecursiveCharacterTextSplitter
import streamlit as st
from langdetect import detect
from deep_translator import GoogleTranslator
import re
def youTubeTranscript (vedio_id:str):
     try:
         transcript = YouTubeTranscriptApi().fetch(vedio_id, languages=['en', 'hi'])
         return transcript.to_raw_data()
     except Exception as e:
         st.error (f"Error fetching transcript: {str(e)}")
     return []

def translate_large_text(text: str, chunk_size=2000):
    translated_texts = []
    start = 0
    while start< len (text):
        chunk= text[start:start + chunk_size]
        translated_chunks= GoogleTranslator(source="auto",target="en").translate(chunk)
        translated_texts.append(translated_chunks)
        start = start + chunk_size
    return " ".join(translated_texts)

    #return " " .join ([seg.text for seg in transcript])
#------------------------------------------------
# splitting transcript into chunks
#------------------------------------------------
def text_splitter (text:str,chunk_size=800, chunk_overlap=120):
    splitter= RecursiveCharacterTextSplitter (chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunk= splitter.split_text(text)
    return chunk

def extract_video_id (video_url):
    match = re.search(r"(?:v=|youtu\.be/)([a-zA-Z0-9_-]{11})", video_url)
    return match.group(1) if match else None


#def translate_to_english(text:str):
    #return GoogleTranslator(source="auto",target="en").translate(text)
#------------------------------------------------
# cleaning garbage characters from chunk 
#------------------------------------------------

def clean_data (transcript_list):
    english_texts =[]
    non_english_text =[]
    for entry in transcript_list:
        text = entry["text"].strip ()
        if not text:
            continue
        lang= detect(text)

        if lang != "en":
            non_english_text.append(text)
        else:
            english_texts.append(text)

    if non_english_text:
        combined_text = " ".join(non_english_text)
        translated_text = translate_large_text(combined_text)
        english_texts.append(translated_text)

    return " ".join(english_texts)