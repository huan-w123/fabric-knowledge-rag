"use client";

import { useState, useRef, useEffect, useCallback } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Separator } from "@/components/ui/separator";
import {
  Sheet, SheetContent, SheetHeader, SheetTitle, SheetTrigger,
} from "@/components/ui/sheet";
import ReactMarkdown from "react-markdown";
import {
  Send, Sparkles, Loader2, Menu, Bot, User, X, Plus, Trash2, MessageSquare,
} from "lucide-react";

const BACKEND = process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:8001";
const STORAGE_KEY = "fabric_chat_sessions";

/* ─── 类型 ─── */
interface Message {
  id: string;
  role: "user" | "assistant" | "status";
  content: string;
  timestamp: Date;
}

interface ChatSession {
  id: string;
  title: string;
  messages: Message[];
  createdAt: number;
}

/* ─── localStorage ─── */
function loadSessions(): ChatSession[] {
  if (typeof window === "undefined") return [];
  try { const raw = localStorage.getItem(STORAGE_KEY); return raw ? JSON.parse(raw) : []; }
  catch { return []; }
}
function saveSessions(sessions: ChatSession[]) {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions)); }
  catch { /* quota */ }
}
function getTitle(msgs: Message[]): string {
  const u = msgs.find(m => m.role === "user");
  return u ? u.content.slice(0, 30) : "新对话";
}

const WELCOME: Message = {
  id: "welcome", role: "assistant",
  content: "您好！我是面料智能顾问，可以向我咨询任何面料相关问题。",
  timestamp: new Date(),
};

/* ─── 快捷问题 ─── */
const QUICK_QUESTIONS = [
  "纯棉和涤纶的优缺点对比",
  "夏季衬衫用什么面料好",
  "面料克重怎么选",
  "防紫外线面料原理是什么",
];

/* ================================================================ */
export default function Home() {
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [activeId, setActiveId] = useState("");
  const [messages, setMessages] = useState<Message[]>([WELCOME]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  /* 恢复会话 */
  useEffect(() => {
    const saved = loadSessions();
    if (saved.length > 0) { setSessions(saved); setActiveId(saved[0].id); setMessages(saved[0].messages); }
  }, []);

  /* 持久化 */
  useEffect(() => {
    if (sessions.length > 0) saveSessions(sessions);
  }, [sessions]);

  /* 同步当前会话 */
  useEffect(() => {
    if (!activeId || messages.length <= 1) return;
    setSessions(prev => prev.map(s => s.id === activeId ? { ...s, messages, title: getTitle(messages) } : s));
  }, [messages, activeId]);

  /* 滚动 */
  useEffect(() => {
    if (scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
  }, [messages]);

  /* ── 会话管理 ── */
  const newSession = () => {
    const s: ChatSession = { id: Date.now().toString(), title: "新对话", messages: [WELCOME], createdAt: Date.now() };
    setSessions(prev => [s, ...prev]);
    setActiveId(s.id);
    setMessages([WELCOME]);
  };
  const switchSession = (id: string) => {
    setActiveId(id);
    const s = sessions.find(x => x.id === id);
    if (s) setMessages(s.messages);
  };
  const deleteSession = (id: string) => {
    const rest = sessions.filter(s => s.id !== id);
    setSessions(rest);
    saveSessions(rest);
    if (activeId === id) {
      if (rest.length > 0) switchSession(rest[0].id);
      else { setActiveId(""); setMessages([WELCOME]); }
    }
  };

  /* ── 发送消息 ── */
  const sendMessage = useCallback(async (content: string) => {
    if (!content.trim() || isLoading) return;
    const um: Message = { id: Date.now().toString(), role: "user", content: content.trim(), timestamp: new Date() };
    const sid = (Date.now() + 0.5).toString();
    const aid = (Date.now() + 1).toString();

    setMessages(prev => [...prev, um]);
    setInput("");
    setIsLoading(true);

    // 显示状态提示
    setMessages(prev => [...prev, {
      id: sid, role: "status",
      content: "正在分析问题...",
      timestamp: new Date(),
    }]);

    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 60000);

    // 构建对话历史: messages不含当前用户消息(setMessages是异步的)
    // 只取最近3轮(6条: user+assistant各3)作为上下文
    const history = messages
      .filter(m => m.id !== "welcome" && m.role !== "status")
      .slice(-6)
      .map(m => ({ role: m.role, content: m.content }));

    try {
      const res = await fetch(`${BACKEND}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: content.trim(), history, user_id: "web", session_id: `w-${Date.now()}` }),
        signal: controller.signal,
      });
      if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let full = "", event = "", buf = "", first = true;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";

        for (const line of lines) {
          const t = line.trim();
          if (!t) { event = ""; continue; }
          if (t.startsWith("event:")) { event = t.slice(6).trim(); }
          else if (t.startsWith("data:")) {
            const d = t.slice(5).trim();
            if (!d) continue;
            if (event === "status") {
              setMessages(prev => prev.map(m => m.id === sid ? { ...m, content: d } : m));
            } else if (event === "token") {
              if (first) {
                setMessages(prev => [...prev.filter(m => m.id !== sid), { id: aid, role: "assistant", content: d, timestamp: new Date() }]);
                first = false;
                full = d;
              } else {
                full += "\n" + d;
                setMessages(prev => prev.map(m => m.id === aid ? { ...m, content: full } : m));
              }
            }
          }
        }
      }
    } catch (err: unknown) {
      const msg = (err as Error)?.name === "AbortError" ? "请求超时，请重试" : "服务异常，请稍后再试";
      setMessages(prev => [...prev.filter(m => m.id !== sid), { id: aid, role: "assistant", content: msg, timestamp: new Date() }]);
    } finally {
      clearTimeout(timeout);
      setIsLoading(false);
      inputRef.current?.focus();
    }
  }, [messages, isLoading]);

  /* ── 渲染 Markdown ── */
  const renderMsg = (msg: Message) => {
    if (msg.role === "status") {
      return <div className="flex items-center gap-2 text-sm text-amber-600"><Loader2 className="w-3.5 h-3.5 animate-spin" /><span>{msg.content}</span></div>;
    }
    if (msg.role === "assistant") {
      return (
        <div className="text-sm text-gray-700 leading-relaxed
          [&_h2]:text-base [&_h2]:font-bold [&_h2]:mt-4 [&_h2]:mb-2
          [&_h3]:text-sm [&_h3]:font-bold [&_h3]:mt-3 [&_h3]:mb-1
          [&_strong]:font-bold [&_strong]:text-gray-900
          [&_p]:mb-2 [&_ul]:ml-4 [&_ol]:ml-5 [&_li]:mb-0.5
          [&_table]:text-xs [&_table]:w-full [&_table]:my-2
          [&_th]:border [&_th]:border-gray-300 [&_th]:bg-gray-50 [&_th]:px-2 [&_th]:py-1
          [&_td]:border [&_td]:border-gray-200 [&_td]:px-2 [&_td]:py-1">
          <ReactMarkdown>{msg.content}</ReactMarkdown>
        </div>
      );
    }
    return <span className="whitespace-pre-wrap text-sm">{msg.content}</span>;
  };

  /* ── 侧边栏: 历史对话列表 ── */
  const Sidebar = () => (
    <div className="flex flex-col h-full">
      <div className="p-4 pb-2 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-amber-500 to-orange-600 flex items-center justify-center">
            <Sparkles className="w-4 h-4 text-white" />
          </div>
          <h2 className="font-bold text-sm">历史对话</h2>
        </div>
        <Button size="icon" variant="ghost" onClick={newSession} title="新对话">
          <Plus className="w-4 h-4" />
        </Button>
      </div>
      <Separator />
      <div className="flex-1 overflow-y-auto p-2">
        {sessions.length === 0 ? (
          <p className="text-xs text-muted-foreground text-center py-8">暂无历史对话</p>
        ) : (
          sessions.map(s => (
            <div
              key={s.id}
              onClick={() => { switchSession(s.id); setSidebarOpen(false); }}
              className={`group flex items-center gap-2 px-3 py-2.5 rounded-lg cursor-pointer text-sm transition-colors mb-0.5
                ${s.id === activeId ? "bg-amber-50 text-amber-900 border border-amber-200" : "hover:bg-gray-50 text-gray-700"}`}
            >
              <MessageSquare className="w-3.5 h-3.5 shrink-0 text-gray-400" />
              <span className="flex-1 truncate">{s.title}</span>
              <button
                onClick={(e) => { e.stopPropagation(); deleteSession(s.id); }}
                className="opacity-0 group-hover:opacity-100 hover:text-red-500 transition-opacity"
              >
                <Trash2 className="w-3 h-3" />
              </button>
            </div>
          ))
        )}
      </div>
      <Separator />
      <div className="p-3">
        <Button variant="outline" size="sm" className="w-full text-xs" onClick={newSession}>
          <Plus className="w-3.5 h-3.5 mr-1" /> 新建对话
        </Button>
      </div>
    </div>
  );

  /* ================================================================ */
  return (
    <div className="flex h-screen bg-gray-50/80">
      {/* 桌面端侧边栏 */}
      <aside className="hidden lg:flex w-64 bg-white border-r border-gray-200/80 flex-col">
        <Sidebar />
      </aside>

      <main className="flex-1 flex flex-col min-w-0">
        {/* 顶部 */}
        <header className="bg-white/80 backdrop-blur-md border-b border-gray-200/60 px-4 py-3 flex items-center shrink-0 z-10">
          <Sheet open={sidebarOpen} onOpenChange={setSidebarOpen}>
            <SheetTrigger asChild>
              <Button variant="ghost" size="icon" className="lg:hidden mr-2">
                <Menu className="w-5 h-5" />
              </Button>
            </SheetTrigger>
            <SheetContent side="left" className="w-64 p-0">
              <SheetHeader className="sr-only"><SheetTitle>历史对话</SheetTitle></SheetHeader>
              <Sidebar />
            </SheetContent>
          </Sheet>
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-amber-500 to-orange-600 flex items-center justify-center shadow-sm">
              <Sparkles className="w-4 h-4 text-white" />
            </div>
            <div>
              <h1 className="font-bold text-base text-gray-800 leading-tight">面料智能顾问</h1>
              <p className="text-xs text-muted-foreground">基于 RAG 的服装面料知识问答</p>
            </div>
          </div>
        </header>

        {/* 聊天区 */}
        <div ref={scrollRef} className="flex-1 overflow-y-auto">
          <div className="max-w-3xl mx-auto px-4 py-6 space-y-5">
            {messages.map(msg => {
              if (msg.role === "status") {
                return (
                  <div key={msg.id} className="flex justify-center py-2">
                    <div className="bg-amber-50 border border-amber-200 rounded-full px-4 py-1.5 flex items-center gap-2 text-sm text-amber-700">
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      <span>{msg.content}</span>
                    </div>
                  </div>
                );
              }
              const isUser = msg.role === "user";
              return (
                <div key={msg.id} className={`flex gap-3 ${isUser ? "flex-row-reverse" : ""}`}>
                  <div className={`w-8 h-8 rounded-full flex items-center justify-center shrink-0 shadow-sm ${isUser ? "bg-gray-800" : "bg-gradient-to-br from-amber-500 to-orange-600"}`}>
                    {isUser ? <User className="w-4 h-4 text-white" /> : <Bot className="w-4 h-4 text-white" />}
                  </div>
                  <div className={`max-w-[80%] ${isUser ? "items-end" : "items-start"}`}>
                    <div className={`rounded-2xl px-4 py-3 text-sm ${isUser ? "bg-gray-800 text-white rounded-tr-md" : "bg-white text-gray-700 border border-gray-100 shadow-sm rounded-tl-md"}`}>
                      {renderMsg(msg)}
                    </div>
                  </div>
                </div>
              );
            })}

            {/* 快捷问题 */}
            {messages.length <= 1 && !isLoading && (
              <div className="mt-6">
                <p className="text-sm text-muted-foreground mb-3">快速开始</p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  {QUICK_QUESTIONS.map((q, i) => (
                    <button key={i} onClick={() => sendMessage(q)}
                      className="text-left p-3 bg-white rounded-xl border border-gray-100 hover:border-gray-200 hover:shadow-sm text-sm text-gray-600 transition-all">
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* 输入框 */}
        <div className="bg-white/80 backdrop-blur-md border-t border-gray-200/60 p-4">
          <div className="max-w-3xl mx-auto flex gap-3">
            <Input
              ref={inputRef}
              value={input}
              onChange={e => setInput(e.target.value)}
              onKeyDown={e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(input); } }}
              placeholder="输入面料相关问题..."
              disabled={isLoading}
              className="flex-1"
            />
            <Button onClick={() => sendMessage(input)} disabled={isLoading || !input.trim()} className="bg-gradient-to-r from-amber-500 to-orange-600 hover:from-amber-600 hover:to-orange-700">
              {isLoading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
            </Button>
          </div>
        </div>
      </main>
    </div>
  );
}
