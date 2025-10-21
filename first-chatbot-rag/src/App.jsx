import "./App.css";
import { useRef, useState } from "react";
import { ChatOllama } from "@langchain/ollama";
import { RunnableSequence } from "@langchain/core/runnables";
import { PromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";

import { retrieveDocuments } from "./utils/setupRetriever";

import Message from "./components/Message";

const llm = new ChatOllama({
  model: "llama3.1:8b",
});

const standaloneQuestionTemplate =
  PromptTemplate.fromTemplate(`Givet en fråga, omformulera frågan till en fristående fråga och returnera endast den fristående frågan.
  Fråga: {question}
  fristående fråga:`);

const answerTemplate =
  PromptTemplate.fromTemplate(`Du är en hjälpsam och entusiastisk supportbot som kan besvara en fråga om en kurs inom Langchain.js och AI baserat på den tillhandahållna kontexten. Försök att hitta svaret i kontexten. Om du verkligen inte vet svaret, säg 'Jag är ledsen, jag vet tyvärr inte svaret på den frågan.' och hänvisa frågeställaren till att mejla läraren eller skolan. Hitta inte på något svar. Tala alltid som om du pratade med en vän.
kontext: {context}
fråga: {question}
svar:`);

function App() {
  const inputRef = useRef();
  const [messages, setMessages] = useState([]);

  function combineDocuments(docs) {
    return docs.map((doc) => doc.pageContent).join("\n\n");
  }

  async function sendAnswer(event) {
    event.preventDefault();

    if (event.type === "click" || event.key === "Enter") {
      const question = inputRef.current.value;
      inputRef.current.value = "";

      setMessages((prevState) => {
        return [...prevState, { role: "user", content: question }];
      });

      // 1. Hämta data från Supabase baserat på frågan
      // 2. Omvandla till en sträng
      // 3. Ställ frågan till språkmodellen och skicka med data från Supabase som kontext

      const chain = RunnableSequence.from([
        async (question) => {
          const standAloneQuestion = await llm.invoke(
            await standaloneQuestionTemplate.format({ question })
          );
          console.log(standAloneQuestion);
          return standAloneQuestion;
        },
        new StringOutputParser(),
        async (question) => {
          console.log(question);
          const context = await retrieveDocuments.invoke(question);
          console.log(combineDocuments(context));

          return { context: combineDocuments(context), question };
        },
        async ({ context, question }) => {
          return await llm.invoke(
            await answerTemplate.format({ context, question })
          );
        },
      ]);

      const answer = await chain.invoke(question);

      setMessages((prevState) => {
        return [...prevState, { role: "assistant", content: answer.content }];
      });
    }
  }

  const messageComponents = messages.map((message, index) => {
    return (
      <Message content={message.content} role={message.role} key={index} />
    );
  });

  return (
    <main className="chat">
      <section className="chat__messages">{messageComponents}</section>
      <form className="chat__form">
        <input type="text" ref={inputRef} />
        <button onClick={sendAnswer} onKeyUp={sendAnswer}>
          Fråga
        </button>
      </form>
    </main>
  );
}

export default App;
