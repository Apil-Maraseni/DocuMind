
import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import "./App.css";

function createConversation() {
  return {
    id: crypto.randomUUID(),
    title: "New conversation",
    messages: [],
    createdAt: Date.now(),
    updatedAt: Date.now(),
  };
}

function App() {
  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);

  const [uploadedDocument, setUploadedDocument] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem("documind_document")) || null;
    } catch {
      return null;
    }
  });

  const [error, setError] = useState("");
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);

  // Load conversations and migrate the previous single-chat history.
  const [chatState, setChatState] = useState(() => {
    try {
      const savedConversations = JSON.parse(
        localStorage.getItem("documind_conversations")
      );

      if (Array.isArray(savedConversations) && savedConversations.length > 0) {
        const savedActiveId = localStorage.getItem(
          "documind_active_conversation"
        );

        return {
          conversations: savedConversations,
          activeId: savedConversations.some(
            (chat) => chat.id === savedActiveId
          )
            ? savedActiveId
            : savedConversations[0].id,
        };
      }

      // Migrate messages from the previous version.
      const oldMessages = JSON.parse(
        localStorage.getItem("documind_messages")
      );

      const initialChat = createConversation();

      if (Array.isArray(oldMessages) && oldMessages.length > 0) {
        initialChat.messages = oldMessages;
        initialChat.title = oldMessages[0].question.slice(0, 35);
        if (oldMessages[0].question.length > 35) {
          initialChat.title += "...";
        }
      }

      return {
        conversations: [initialChat],
        activeId: initialChat.id,
      };
    } catch {
      const initialChat = createConversation();

      return {
        conversations: [initialChat],
        activeId: initialChat.id,
      };
    }
  });

  const activeConversation =
    chatState.conversations.find(
      (chat) => chat.id === chatState.activeId
    ) || null;

  const messages = activeConversation?.messages || [];

  // Persist document information.
  useEffect(() => {
    localStorage.setItem(
      "documind_document",
      JSON.stringify(uploadedDocument)
    );
  }, [uploadedDocument]);

  // Persist all conversations and the selected conversation.
  useEffect(() => {
    localStorage.setItem(
      "documind_conversations",
      JSON.stringify(chatState.conversations)
    );

    localStorage.setItem(
      "documind_active_conversation",
      chatState.activeId
    );
  }, [chatState]);

  // Create a new conversation.
  function handleNewChat() {
    const newChat = createConversation();

    setChatState((prev) => ({
      conversations: [newChat, ...prev.conversations],
      activeId: newChat.id,
    }));

    setQuestion("");
    setError("");
  }

  // Switch between conversations.
  function handleSelectChat(chatId) {
    setChatState((prev) => ({
      ...prev,
      activeId: chatId,
    }));

    setQuestion("");
    setError("");
  }

  // Delete a conversation.
  function handleDeleteChat(e, chatId) {
    e.stopPropagation();

    setChatState((prev) => {
      const remaining = prev.conversations.filter(
        (chat) => chat.id !== chatId
      );

      if (remaining.length === 0) {
        const newChat = createConversation();

        return {
          conversations: [newChat],
          activeId: newChat.id,
        };
      }

      return {
        conversations: remaining,
        activeId:
          prev.activeId === chatId
            ? remaining[0].id
            : prev.activeId,
      };
    });

    setQuestion("");
    setError("");
  }

  // Upload PDF.
  async function handleUpload() {
    if (!file || uploading) return;

    setUploading(true);
    setError("");

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch("http://127.0.0.1:8000/upload", {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Upload failed.");
      }

      setUploadedDocument(data);
      setFile(null);
      setQuestion("");

      // Start fresh when the active PDF is replaced.
      const newChat = createConversation();

      setChatState({
        conversations: [newChat],
        activeId: newChat.id,
      });
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  }

  // Ask a question.
  async function handleAsk() {
    if (
      !question.trim() ||
      !uploadedDocument ||
      !activeConversation ||
      asking
    ) {
      return;
    }

    const currentQuestion = question.trim();
    const conversationId = activeConversation.id;

    setAsking(true);
    setError("");

    try {
      const response = await fetch("http://127.0.0.1:8000/ask", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ question: currentQuestion }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Unable to get an answer.");
      }

      setChatState((prev) => ({
        ...prev,
        conversations: prev.conversations.map((chat) => {
          if (chat.id !== conversationId) return chat;

          const updatedMessages = [
            ...chat.messages,
            {
              question: currentQuestion,
              answer: data.answer,
              sources: data.sources || [],
            },
          ];

          let updatedTitle = chat.title;

          if (chat.messages.length === 0) {
            updatedTitle = currentQuestion.slice(0, 35);

            if (currentQuestion.length > 35) {
              updatedTitle += "...";
            }
          }

          return {
            ...chat,
            title: updatedTitle,
            messages: updatedMessages,
            updatedAt: Date.now(),
          };
        }),
      }));

      setQuestion("");
    } catch (err) {
      setError(err.message);
    } finally {
      setAsking(false);
    }
  }

  // Validate selected PDF.
  function handleFileChange(e) {
    const selectedFile = e.target.files[0];

    if (!selectedFile) return;

    if (!selectedFile.name.toLowerCase().endsWith(".pdf")) {
      setError("Please select a PDF file.");
      setFile(null);
      e.target.value = "";
      return;
    }

    setFile(selectedFile);
    setError("");
  }

  const sortedConversations = [...chatState.conversations].sort(
    (a, b) => b.updatedAt - a.updatedAt
  );

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">D</div>
          <h2>DocuMind</h2>
        </div>

        <button className="new-chat" onClick={handleNewChat}>
          + New conversation
        </button>

        <div className="sidebar-section">
          <p className="section-label">WORKSPACE</p>

          <div className="sidebar-item active">
            ▤ Document chat
          </div>

          <div className="sidebar-item">
            ◷ Recent conversations
          </div>

          <p className="section-label conversation-heading">
            YOUR CONVERSATIONS
          </p>

          <div className="conversation-list">
            {sortedConversations.map((chat) => (
              <div
                key={chat.id}
                className={`conversation-sidebar-item ${
                  chat.id === chatState.activeId ? "selected" : ""
                }`}
                onClick={() => handleSelectChat(chat.id)}
              >
                <span className="conversation-title">
                  {chat.title}
                </span>

                <button
                  className="delete-chat"
                  title="Delete conversation"
                  onClick={(e) => handleDeleteChat(e, chat.id)}
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        </div>

        <div className="sidebar-bottom">
          <div className="profile-icon">A</div>
          <div>
            <strong>My Workspace</strong>
            <p>Personal workspace</p>
          </div>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div>
            <span className="breadcrumb">Workspace</span>
            <span className="separator"> / </span>
            <strong>Document chat</strong>
          </div>

          <div className="status">
            <span className="status-dot"></span>
            AI Assistant
          </div>
        </header>

        <section className="chat-area">
          <div className="welcome">
            <div className="welcome-icon">✳</div>

            <p className="eyebrow">YOUR AI STUDY ASSISTANT</p>

            <h1>Understand your documents.</h1>

            <p className="subtitle">
              Upload a PDF, ask questions, and get answers grounded
              in your documents.
            </p>

            <div className="upload-box">
              <div className="upload-icon">↑</div>

              {uploadedDocument ? (
                <>
                  <h3>Document ready!</h3>
                  <p>{uploadedDocument.filename}</p>
                  <p>
                    {uploadedDocument.pages} pages · {uploadedDocument.chunks} chunks
                  </p>
                  <p className="file-hint">
                    Your document is ready for questions.
                  </p>
                </>
              ) : (
                <>
                  <h3>Upload your document</h3>
                  <p>Start by adding a PDF to your workspace.</p>
                </>
              )}

              <input
                type="file"
                accept=".pdf,application/pdf"
                id="pdf-upload"
                hidden
                onChange={handleFileChange}
                disabled={uploading}
              />

              <button
                className="upload-button"
                disabled={uploading}
                onClick={() =>
                  window.document.getElementById("pdf-upload").click()
                }
              >
                {uploadedDocument ? "Replace PDF" : "Choose PDF"}
              </button>

              {file && (
                <>
                  <p>Selected: {file.name}</p>

                  <button
                    className="upload-button"
                    onClick={handleUpload}
                    disabled={uploading}
                  >
                    {uploading
                      ? "Processing document..."
                      : uploadedDocument
                        ? "Confirm replacement"
                        : "Upload document"}
                  </button>
                </>
              )}

              {error && <p className="error-message">{error}</p>}

              <span className="file-hint">PDF documents only</span>
            </div>

            {uploadedDocument && (
              <div className="question-section">
                {messages.length === 0 && (
                  <>
                    <h2>Ask your document</h2>
                    <p>What would you like to know?</p>
                  </>
                )}

                <div className="conversation-history">
                  {messages.map((message, index) => (
                    <div className="conversation-item" key={index}>
                      <div className="user-message">
                        <strong>You</strong>
                        <p>{message.question}</p>
                      </div>

                      <div className="answer-box">
                        <h3>DocuMind</h3>

                        <div className="answer-text markdown-content">
                          <ReactMarkdown remarkPlugins={[remarkGfm]}>
                            {message.answer}
                          </ReactMarkdown>
                        </div>

                        {message.sources?.length > 0 && (
                          <div className="sources">
                            <h4>Sources</h4>

                            {message.sources.map((source, sourceIndex) => (
                              <div className="source-item" key={sourceIndex}>
                                Chunk {source.chunk_index} · Pages{" "}
                                {source.pages?.join(", ")}
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                </div>

                <div className="question-input">
                  <textarea
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey) {
                        e.preventDefault();
                        handleAsk();
                      }
                    }}
                    placeholder="Ask anything about your PDF..."
                    rows={3}
                    disabled={asking}
                  />

                  <button
                    className="upload-button"
                    onClick={handleAsk}
                    disabled={asking || !question.trim()}
                  >
                    {asking ? "Thinking..." : "Ask question"}
                  </button>
                </div>

                {error && <p className="error-message">{error}</p>}
              </div>
            )}

            {!uploadedDocument && (
              <div className="suggestions">
                <p>WHAT YOU CAN DO</p>

                <div className="suggestion-list">
                  <div>⌕ <span>Find important information</span></div>
                  <div>≡ <span>Summarise complex sections</span></div>
                  <div>↗ <span>Explore specific topics</span></div>
                </div>
              </div>
            )}
          </div>
        </section>

        <footer className="footer">
          <p>DocuMind · AI-powered document understanding</p>
        </footer>
      </main>
    </div>
  );
}

export default App;
