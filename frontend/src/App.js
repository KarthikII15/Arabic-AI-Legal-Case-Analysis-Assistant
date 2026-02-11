import React, { useState, useEffect, useRef, useCallback } from 'react';
import axios from 'axios';
import { Button } from '@/components/ui/button';
import { ScrollArea } from '@/components/ui/scroll-area';
import { Avatar, AvatarFallback } from '@/components/ui/avatar';
import { Separator } from '@/components/ui/separator';
import { 
  Send, 
  Paperclip, 
  Plus, 
  MessageSquare, 
  Trash2, 
  Menu,
  X,
  Scale,
  FileText,
  HelpCircle,
  Tag,
  Loader2,
  ChevronRight
} from 'lucide-react';
import '@/App.css';

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

// Typing Indicator Component
const TypingIndicator = () => (
  <div className="typing-indicator" data-testid="typing-indicator">
    <span></span>
    <span></span>
    <span></span>
  </div>
);

// Message Bubble Component
const MessageBubble = ({ message, isUser }) => {
  const formatContent = (content) => {
    // Convert markdown-like formatting
    return content
      .split('\n')
      .map((line, i) => {
        // Bold text
        line = line.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
        // Bullet points
        if (line.startsWith('•') || line.startsWith('-')) {
          return <li key={i} className="ml-4" dangerouslySetInnerHTML={{ __html: line.substring(1) }} />;
        }
        return <p key={i} className="mb-1" dangerouslySetInnerHTML={{ __html: line }} />;
      });
  };

  return (
    <div 
      className={`message-wrapper ${isUser ? 'user-message' : 'assistant-message'}`}
      data-testid={`message-${isUser ? 'user' : 'assistant'}`}
    >
      {!isUser && (
        <Avatar className="message-avatar">
          <AvatarFallback className="bg-primary text-primary-foreground">
            <Scale className="w-4 h-4" />
          </AvatarFallback>
        </Avatar>
      )}
      <div className={`message-bubble ${isUser ? 'user-bubble' : 'assistant-bubble'}`}>
        <div className="message-content">
          {formatContent(message.content)}
        </div>
        <div className="message-time">
          {new Date(message.timestamp).toLocaleTimeString('ar-SA', { 
            hour: '2-digit', 
            minute: '2-digit' 
          })}
        </div>
      </div>
      {isUser && (
        <Avatar className="message-avatar">
          <AvatarFallback className="bg-accent">
            <span className="text-sm font-medium">أنت</span>
          </AvatarFallback>
        </Avatar>
      )}
    </div>
  );
};

// Quick Reply Button Component
const QuickReplyButton = ({ reply, onClick }) => {
  const icons = {
    analyze: <Scale className="w-4 h-4" />,
    summarize: <FileText className="w-4 h-4" />,
    classify: <Tag className="w-4 h-4" />,
    help: <HelpCircle className="w-4 h-4" />
  };

  return (
    <button
      className="quick-reply-btn"
      onClick={() => onClick(reply)}
      data-testid={`quick-reply-${reply.id}`}
    >
      {icons[reply.action] || <ChevronRight className="w-4 h-4" />}
      <span>{reply.text_ar}</span>
    </button>
  );
};

// Conversation Item Component
const ConversationItem = ({ conversation, isActive, onClick, onDelete }) => (
  <div 
    className={`conversation-item ${isActive ? 'active' : ''}`}
    onClick={onClick}
    data-testid={`conversation-${conversation.id}`}
  >
    <MessageSquare className="w-4 h-4 flex-shrink-0" />
    <span className="conversation-title">{conversation.title}</span>
    <button 
      className="delete-btn"
      onClick={(e) => {
        e.stopPropagation();
        onDelete(conversation.id);
      }}
      data-testid={`delete-conversation-${conversation.id}`}
    >
      <Trash2 className="w-3.5 h-3.5" />
    </button>
  </div>
);

function App() {
  const [conversations, setConversations] = useState([]);
  const [activeConversation, setActiveConversation] = useState(null);
  const [messages, setMessages] = useState([]);
  const [inputValue, setInputValue] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [isTyping, setIsTyping] = useState(false);
  const [quickReplies, setQuickReplies] = useState([]);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [healthStatus, setHealthStatus] = useState('checking');
  
  const messagesEndRef = useRef(null);
  const fileInputRef = useRef(null);
  const inputRef = useRef(null);

  // Scroll to bottom
  const scrollToBottom = useCallback(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, []);

  useEffect(() => {
    scrollToBottom();
  }, [messages, isTyping, scrollToBottom]);

  // Check health
  const checkHealth = useCallback(async () => {
    try {
      const res = await axios.get(`${API}/health`);
      setHealthStatus(res.data.ai_loaded ? 'connected' : 'loading');
    } catch {
      setHealthStatus('disconnected');
    }
  }, []);

  // Load initial data
  useEffect(() => {
    const init = async () => {
      await checkHealth();
      await loadConversations();
      await loadQuickReplies();
    };
    init();
    
    const interval = setInterval(checkHealth, 10000);
    return () => clearInterval(interval);
  }, [checkHealth]);

  // Load conversations
  const loadConversations = async () => {
    try {
      const res = await axios.get(`${API}/conversations`);
      setConversations(res.data);
      if (res.data.length > 0 && !activeConversation) {
        selectConversation(res.data[0]);
      }
    } catch (err) {
      console.error('Failed to load conversations:', err);
    }
  };

  // Load quick replies
  const loadQuickReplies = async () => {
    try {
      const res = await axios.get(`${API}/quick-replies`);
      setQuickReplies(res.data);
    } catch (err) {
      console.error('Failed to load quick replies:', err);
    }
  };

  // Load messages for a conversation
  const loadMessages = async (conversationId) => {
    try {
      const res = await axios.get(`${API}/conversations/${conversationId}/messages`);
      setMessages(res.data);
    } catch (err) {
      console.error('Failed to load messages:', err);
    }
  };

  // Select conversation
  const selectConversation = (conversation) => {
    setActiveConversation(conversation);
    loadMessages(conversation.id);
  };

  // Create new conversation
  const createNewConversation = async () => {
    try {
      const res = await axios.post(`${API}/conversations`);
      const newConv = res.data;
      setConversations(prev => [newConv, ...prev]);
      setActiveConversation(newConv);
      setMessages([]);
      inputRef.current?.focus();
    } catch (err) {
      console.error('Failed to create conversation:', err);
    }
  };

  // Delete conversation
  const deleteConversation = async (conversationId) => {
    try {
      await axios.delete(`${API}/conversations/${conversationId}`);
      setConversations(prev => prev.filter(c => c.id !== conversationId));
      if (activeConversation?.id === conversationId) {
        const remaining = conversations.filter(c => c.id !== conversationId);
        if (remaining.length > 0) {
          selectConversation(remaining[0]);
        } else {
          setActiveConversation(null);
          setMessages([]);
        }
      }
    } catch (err) {
      console.error('Failed to delete conversation:', err);
    }
  };

  // Send message
  const sendMessage = async (content) => {
    if (!content.trim() || !activeConversation) return;

    setIsLoading(true);
    setInputValue('');

    try {
      // Send user message
      const userMsgRes = await axios.post(
        `${API}/conversations/${activeConversation.id}/messages`,
        {
          conversation_id: activeConversation.id,
          content: content.trim(),
          content_type: 'text'
        }
      );
      
      setMessages(prev => [...prev, userMsgRes.data]);
      setIsTyping(true);

      // Get AI response
      const aiRes = await axios.post(`${API}/chat`, {
        conversation_id: activeConversation.id,
        content: content.trim(),
        content_type: 'text'
      });

      setIsTyping(false);
      setMessages(prev => [...prev, aiRes.data]);

      // Reload conversations to update titles
      loadConversations();
    } catch (err) {
      console.error('Failed to send message:', err);
      setIsTyping(false);
    } finally {
      setIsLoading(false);
    }
  };

  // Handle file upload
  const handleFileUpload = async (event) => {
    const file = event.target.files?.[0];
    if (!file || !activeConversation) return;

    setIsLoading(true);

    try {
      const formData = new FormData();
      formData.append('file', file);

      // Upload and extract text
      const uploadRes = await axios.post(`${API}/upload`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });

      const extractedText = uploadRes.data.text;

      // Send as message
      const userMsgRes = await axios.post(
        `${API}/conversations/${activeConversation.id}/messages`,
        {
          conversation_id: activeConversation.id,
          content: `📎 تم رفع ملف: ${file.name}\n\n${extractedText.substring(0, 500)}...`,
          content_type: 'file',
          metadata: { filename: file.name, length: extractedText.length }
        }
      );

      setMessages(prev => [...prev, userMsgRes.data]);
      setIsTyping(true);

      // Get AI analysis
      const aiRes = await axios.post(`${API}/chat`, {
        conversation_id: activeConversation.id,
        content: extractedText,
        content_type: 'text'
      });

      setIsTyping(false);
      setMessages(prev => [...prev, aiRes.data]);
      loadConversations();
    } catch (err) {
      console.error('File upload failed:', err);
      setIsTyping(false);
      alert(err.response?.data?.detail || 'فشل رفع الملف');
    } finally {
      setIsLoading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  // Handle quick reply
  const handleQuickReply = (reply) => {
    const messages_map = {
      analyze: 'أريد تحليل قضية قانونية. ما هي المعلومات المطلوبة؟',
      summarize: 'أريد تلخيص نص قانوني. كيف يمكنني البدء؟',
      classify: 'كيف يمكنني تصنيف قضية قانونية؟',
      help: 'مساعدة'
    };
    sendMessage(messages_map[reply.action] || reply.text_ar);
  };

  // Handle key press
  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage(inputValue);
    }
  };

  return (
    <div className="app-container" data-testid="app-container">
      {/* Sidebar */}
      <aside className={`sidebar ${sidebarOpen ? 'open' : 'closed'}`} data-testid="sidebar">
        <div className="sidebar-header">
          <div className="logo-section">
            <Scale className="w-6 h-6 text-primary" />
            <span className="logo-text">المساعد القانوني</span>
          </div>
          <Button
            variant="ghost"
            size="icon"
            onClick={() => setSidebarOpen(false)}
            className="sidebar-close-btn"
            data-testid="close-sidebar-btn"
          >
            <X className="w-5 h-5" />
          </Button>
        </div>

        <Button 
          className="new-chat-btn"
          onClick={createNewConversation}
          data-testid="new-chat-btn"
        >
          <Plus className="w-4 h-4" />
          <span>محادثة جديدة</span>
        </Button>

        <Separator className="my-3" />

        <div className="conversations-label">المحادثات السابقة</div>
        
        <ScrollArea className="conversations-list">
          {conversations.map(conv => (
            <ConversationItem
              key={conv.id}
              conversation={conv}
              isActive={activeConversation?.id === conv.id}
              onClick={() => selectConversation(conv)}
              onDelete={deleteConversation}
            />
          ))}
          {conversations.length === 0 && (
            <div className="empty-conversations">
              لا توجد محادثات سابقة
            </div>
          )}
        </ScrollArea>

        <div className="sidebar-footer">
          <div className={`status-indicator ${healthStatus}`}>
            <span className="status-dot"></span>
            <span className="status-text">
              {healthStatus === 'connected' ? 'متصل' : 
               healthStatus === 'loading' ? 'جاري التحميل...' : 
               healthStatus === 'checking' ? 'جاري الفحص...' : 'غير متصل'}
            </span>
          </div>
        </div>
      </aside>

      {/* Main Chat Area */}
      <main className="chat-main" data-testid="chat-main">
        {/* Header */}
        <header className="chat-header">
          {!sidebarOpen && (
            <Button
              variant="ghost"
              size="icon"
              onClick={() => setSidebarOpen(true)}
              className="menu-btn"
              data-testid="open-sidebar-btn"
            >
              <Menu className="w-5 h-5" />
            </Button>
          )}
          <div className="header-content">
            <h1 className="header-title">المساعد الذكي للقضايا القانونية</h1>
            <p className="header-subtitle">AI Legal Case Analysis Assistant</p>
          </div>
        </header>

        {/* Messages Area */}
        <ScrollArea className="messages-area" data-testid="messages-area">
          <div className="messages-container">
            {messages.length === 0 && activeConversation && (
              <div className="welcome-section" data-testid="welcome-section">
                <div className="welcome-icon">
                  <Scale className="w-16 h-16 text-primary" />
                </div>
                <h2 className="welcome-title">مرحباً بك في المساعد القانوني الذكي</h2>
                <p className="welcome-subtitle">
                  يمكنني مساعدتك في تحليل وتلخيص وتصنيف القضايا القانونية
                </p>
                <div className="welcome-quick-replies">
                  {quickReplies.map(reply => (
                    <QuickReplyButton 
                      key={reply.id} 
                      reply={reply} 
                      onClick={handleQuickReply}
                    />
                  ))}
                </div>
              </div>
            )}

            {!activeConversation && (
              <div className="no-conversation" data-testid="no-conversation">
                <Scale className="w-20 h-20 text-muted-foreground mb-4" />
                <h2 className="text-xl font-semibold mb-2">ابدأ محادثة جديدة</h2>
                <p className="text-muted-foreground mb-4">
                  اضغط على "محادثة جديدة" للبدء
                </p>
                <Button onClick={createNewConversation} data-testid="start-chat-btn">
                  <Plus className="w-4 h-4 mr-2" />
                  محادثة جديدة
                </Button>
              </div>
            )}

            {messages.map(msg => (
              <MessageBubble 
                key={msg.id} 
                message={msg} 
                isUser={msg.role === 'user'} 
              />
            ))}

            {isTyping && (
              <div className="message-wrapper assistant-message">
                <Avatar className="message-avatar">
                  <AvatarFallback className="bg-primary text-primary-foreground">
                    <Scale className="w-4 h-4" />
                  </AvatarFallback>
                </Avatar>
                <div className="message-bubble assistant-bubble typing-bubble">
                  <TypingIndicator />
                </div>
              </div>
            )}

            <div ref={messagesEndRef} />
          </div>
        </ScrollArea>

        {/* Quick Replies (shown after messages exist) */}
        {messages.length > 0 && activeConversation && (
          <div className="floating-quick-replies" data-testid="floating-quick-replies">
            {quickReplies.slice(0, 3).map(reply => (
              <QuickReplyButton 
                key={reply.id} 
                reply={reply} 
                onClick={handleQuickReply}
              />
            ))}
          </div>
        )}

        {/* Input Area */}
        {activeConversation && (
          <div className="input-area" data-testid="input-area">
            <div className="input-container">
              <input
                type="file"
                ref={fileInputRef}
                onChange={handleFileUpload}
                accept=".pdf,.docx,.txt"
                className="hidden"
                data-testid="file-input"
              />
              <Button
                variant="ghost"
                size="icon"
                onClick={() => fileInputRef.current?.click()}
                disabled={isLoading}
                className="attach-btn"
                data-testid="attach-btn"
              >
                <Paperclip className="w-5 h-5" />
              </Button>
              
              <textarea
                ref={inputRef}
                value={inputValue}
                onChange={(e) => setInputValue(e.target.value)}
                onKeyPress={handleKeyPress}
                placeholder="اكتب رسالتك هنا... أو ارفع ملفاً للتحليل"
                className="message-input"
                rows={1}
                disabled={isLoading}
                data-testid="message-input"
              />
              
              <Button
                onClick={() => sendMessage(inputValue)}
                disabled={isLoading || !inputValue.trim()}
                className="send-btn"
                data-testid="send-btn"
              >
                {isLoading ? (
                  <Loader2 className="w-5 h-5 animate-spin" />
                ) : (
                  <Send className="w-5 h-5" />
                )}
              </Button>
            </div>
            <p className="input-hint">
              اضغط Enter للإرسال • يدعم ملفات PDF و DOCX و TXT
            </p>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
