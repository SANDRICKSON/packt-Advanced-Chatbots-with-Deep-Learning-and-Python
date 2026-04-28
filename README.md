

## **1. მონაცემების ჩატვირთვა**
```python
with open("data/train_qa.txt",'rb') as f:
    train_data = pickle.load(f)
with open("data/test_qa.txt",'rb') as f:
    test_data = pickle.load(f)
```
- იხსნება ორი ფაილი: `train_qa.txt` (სავარჯიშო) და `test_qa.txt` (ტესტისთვის).
- ისინი შეიცავენ **ინგლისურ ენაზე** მოთხრობებს, კითხვებსა და პასუხებს.
- `pickle.load` კითხულობს Python-ის ობიექტებს (სავარაუდოდ სიების სია).

---

## **2. მონაცემების სტრუქტურა**
```python
train_data[0]
```
მაგალითი:
```
(['Mary', 'moved', 'to', 'the', 'bathroom', '.', ...],
 ['Is', 'Sandra', 'in', 'the', 'hallway', '?'],
 'no')
```
ეს ნიშნავს, რომ თითოეული ელემენტი შეიცავს:
1. **მოთხრობა** – სიტყვების სია (story)
2. **კითხვა** – სიტყვების სია (question)
3. **პასუხი** – `'yes'` ან `'no'`

---

## **3. ლექსიკონის (vocabulary) შექმნა**
```python
vocab = set()
for story, question, answer in all_data:
    vocab = vocab.union(set(story))
    vocab = vocab.union(set(question))
vocab.add('no')
vocab.add('yes')
```
- `vocab` არის ყველა უნიკალური სიტყვის კრებული.
- დამატებულია `'no'` და `'yes'`.

```python
vocab_len = len(vocab) + 1   # +1 არის padding-ისთვის (0)
```
შედეგი: `38` (პატარა ლექსიკონი).

---

## **4. მაქსიმალური სიგრძის განსაზღვრა**
```python
max_story_lens = max([len(data[0]) for data in all_data])  # 156
max_question = max([len(data[1]) for data in all_data])   # 6
```
- მოთხრობები მაქსიმუმ 156 სიტყვა.
- კითხვები მაქსიმუმ 6 სიტყვა.

---

## **5. ტექსტის რიცხვებად გარდაქმნა (Tokenizer)**
```python
tokenizer = Tokenizer(filters=[])
tokenizer.fit_on_texts(vocab)
```
- `Tokenizer` Keras-დან – თითოეულ სიტყვას მიანიჭებს ინდექსს.
- `filters=[]` – არაფერს არ შლის, მაგ. წერტილებს ინარჩუნებს.

```python
tokenizer.word_index
```
მაგალითი:
```
{'apple': 1, 'is': 2, 'dropped': 3, ..., 'bedroom': 37}
```
> ყურადღება: `'yes'`-ს ინდექსი 23, `'no'`-ს 9.

---

## **6. მონაცემების ვექტორიზაცია**
```python
def vectorize_stories(data, word_index, max_story_len, max_question_len):
    X, Xq, Y = [], [], []
    for story, question, answer in data:
        x = [word_index[word.lower()] for word in story]
        xq = [word_index[word.lower()] for word in question]
        y = np.zeros(len(word_index) + 1)   # One-hot encoding
        y[word_index[answer]] = 1
        X.append(x); Xq.append(xq); Y.append(y)
    return (pad_sequences(X, maxlen=max_story_len),
            pad_sequences(Xq, maxlen=max_question_len),
            np.array(Y))
```
**რას აკეთებს**:
- მოთხრობისა და კითხვის სიტყვებს ცვლის ინდექსებით.
- პასუხს აქცევს **one-hot ვექტორად** (სიგრძე 38, ყველგან 0, გარდა პასუხის ინდექსისა – იქ 1).
- `pad_sequences` – ათანაბრებს ყველა მოთხრობას 156 სიგრძემდე (წინ უმატებს 0-ებს).

---

## **7. მონაცემთა ნაკრების შექმნა**
```python
inputs_train, questions_train, answers_train = vectorize_stories(train_data)
inputs_test, questions_test, answers_test = vectorize_stories(test_data)
```
- `inputs_train` – (10000, 156) – 10 000 მოთხრობა, თითო 156 ციფრი.
- `questions_train` – (10000, 6)
- `answers_train` – (10000, 38) – one-hot vectors.

---

## **8. ნეირონული მოდელის ჩონჩხი (ბოლო ნაწილი)**
```python
input_sequence = Input((max_story_lens,), name='input_sequence')
question = Input((max_story_lens,))
```
- ეს არის Keras-ის Input ფენები (ჯერ არ არის აწყობილი მოდელი).
- `input_sequence` – 156 სიგრძის რიცხვების თანმიმდევრობა (მოთხრობა).
- `question` – ასევე 156 (აქ მაქსიმუმი 6-ია, მაგრამ 156-მდე padding-ით).

```python
vocab_size = len(vocab) + 1  # 38
```

---

## **შეჯამება – რა ხდება ნაბიჯ-ნაბიჯ**

| # | ნაბიჯი | შედეგი |
|---|--------|--------|
| 1 | მონაცემების ჩატვირთვა | 10 000 train + 1000 test |
| 2 | ლექსიკონის შექმნა | 37 უნიკალური სიტყვა + yes/no = 38 |
| 3 | სიგრძის განსაზღვრა | max_story=156, max_question=6 |
| 4 | Tokenizer | სიტყვა → ინდექსი |
| 5 | ვექტორიზაცია | story: (n,156), question: (n,6), answer: (n,38) one-hot |
| 6 | Input ფენები | მზადაა LSTM მოდელისთვის |

---

## **რისთვის არის ეს კოდი?**
ეს კოდი **ამზადებს მონაცემებს** ისეთი მოდელისთვის, როგორიცაა **ფსევდო-მეხსიერების ქსელი (Memory Network)** ან **LSTM**, რომელიც კითხულობს მოთხრობას, სვამს კითხვას და პასუხობს `yes` ან `no`.