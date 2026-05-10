import math
import string
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize


FILE_PATH = Path("news.xml")

if not FILE_PATH.exists():
    FILE_PATH = Path(__file__).resolve().parent.parent / "news.xml"


EXTRA_WEIGHT = 3

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def read_news(file_path):
    tree = ET.parse(file_path)
    root = tree.getroot()

    news_items = []

    for news in root.findall(".//news"):
        header = news.find("./value[@name='head']").text.strip()
        text = news.find("./value[@name='text']").text.strip()
        news_items.append((header, text))

    return news_items


def preprocess_text(text):
    tokens = word_tokenize(text)

    words = []

    for token in tokens:
        token = token.lower()

        if token in string.punctuation:
            continue

        if token in stop_words:
            continue

        lemma = lemmatizer.lemmatize(token)
        words.append(lemma)

    return words


def preprocess_sentence(sentence):
    return " ".join(preprocess_text(sentence))


def calculate_tfidf_scores(processed_sentences, header_words):
    documents = [word_tokenize(sentence) for sentence in processed_sentences]
    document_count = len(documents)

    document_frequency = Counter()

    for document in documents:
        for word in set(document):
            document_frequency[word] += 1

    scores = []

    for document in documents:
        if not document:
            scores.append(0)
            continue

        term_frequency = Counter(document)
        tfidf_values = []

        for word, count in term_frequency.items():
            idf = math.log((1 + document_count) / (1 + document_frequency[word])) + 1
            tfidf = count * idf
            tfidf_values.append((word, tfidf))

        norm = math.sqrt(sum(value ** 2 for _, value in tfidf_values))

        if norm == 0:
            scores.append(0)
            continue

        modified_values = []

        for word, value in tfidf_values:
            normalized_value = value / norm

            if word in header_words:
                normalized_value *= EXTRA_WEIGHT

            modified_values.append(normalized_value)

        scores.append(sum(modified_values) / len(modified_values))

    return scores


def summarize(header, text):
    original_sentences = sent_tokenize(text)
    summary_size = round(math.sqrt(len(original_sentences)))

    processed_sentences = [
        preprocess_sentence(sentence)
        for sentence in original_sentences
    ]

    header_words = set(preprocess_text(header))

    scores = calculate_tfidf_scores(processed_sentences, header_words)

    best_indexes = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )[:summary_size]

    best_indexes.sort()

    return [original_sentences[index] for index in best_indexes]


def main():
    news_items = read_news(FILE_PATH)

    for header, text in news_items:
        summary = summarize(header, text)

        print(f"HEADER: {header}")

        if summary:
            print("TEXT:", summary[0])

            for sentence in summary[1:]:
                print(sentence)
        else:
            print("TEXT:")

        print()


if __name__ == "__main__":
    main()
