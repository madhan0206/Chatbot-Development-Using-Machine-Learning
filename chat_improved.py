import nltk
import numpy as np
import random
import json
import pickle
from tensorflow.keras.models import load_model
from nltk.stem import WordNetLemmatizer
import datetime

lemmatizer = WordNetLemmatizer()

# Load files
model = load_model('chatbot_model_improved.h5')
intents = json.loads(open('intents.json').read())
words = pickle.load(open('words.pkl', 'rb'))
classes = pickle.load(open('classes.pkl', 'rb'))

def clean_up_sentence(sentence):
    ignore_words = ['?', '!', '.', ',', "'", '"', '-', '_', ';', ':']
    sentence_words = nltk.word_tokenize(sentence)
    sentence_words = [lemmatizer.lemmatize(word.lower()) for word in sentence_words if word not in ignore_words]
    return sentence_words

def bow(sentence, words, show_details=True):
    sentence_words = clean_up_sentence(sentence)
    bag = [0]*len(words)  
    for s in sentence_words:
        for i, w in enumerate(words):
            if w == s: 
                bag[i] = 1
    return np.array(bag)

def predict_class(sentence, model):
    p = bow(sentence, words, show_details=False)
    res = model.predict(np.array([p]), verbose=0)[0]
    ERROR_THRESHOLD = 0.25
    results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]
    results.sort(key=lambda x: x[1], reverse=True)
    return_list = []
    for r in results:
        return_list.append({"intent": classes[r[0]], "probability": str(r[1])})
    return return_list

def get_response(ints, intents_json):
    if ints:
        tag = ints[0]['intent']
        list_of_intents = intents_json['intents']
        for i in list_of_intents:
            if i['tag'] == tag:
                result = random.choice(i['responses'])
                break
        return result, tag, float(ints[0]['probability'])
    else:
        return "I'm not sure how to respond to that. Could you try rephrasing your question?", "unknown", 0.0

def chatbot_response(msg):
    ints = predict_class(msg, model)
    res, tag, confidence = get_response(ints, intents)
    return res, tag, confidence

# Function to display a welcome message
def display_welcome():
    print("=" * 60)
    print("            IMPROVED CHATBOT WITH MACHINE LEARNING")
    print("=" * 60)
    print("Hello! I'm an AI chatbot trained on various topics.")
    print("You can ask me about technology, science, AI, programming, and more!")
    print("Type 'quit' to exit the chat.")
    print("-" * 60)

# Function to log conversations
def log_conversation(user_input, bot_response, intent, confidence):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open("chat_log.txt", "a", encoding="utf-8") as log_file:
        log_file.write(f"[{timestamp}] User: {user_input}\n")
        log_file.write(f"[{timestamp}] Bot ({intent}, confidence: {confidence:.2f}): {bot_response}\n")
        log_file.write("-" * 40 + "\n")

# Main chat loop
display_welcome()

print("ChatBot is ready! Start typing your messages.")
print()

while True:
    message = input("You: ")
    if message.lower() == 'quit':
        print("Bot: Goodbye! Thanks for chatting with me.")
        break
        
    response, intent, confidence = chatbot_response(message)
    print(f"Bot: {response} (Intent: {intent}, Confidence: {confidence:.2f})")
    
    # Log the conversation
    log_conversation(message, response, intent, confidence)
    
    print()
