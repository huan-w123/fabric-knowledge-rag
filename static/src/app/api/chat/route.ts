import { NextRequest, NextResponse } from "next/server";

const BACKEND = process.env.BACKEND_URL || "http://localhost:8001";

export async function POST(request: NextRequest) {
  try {
    const body = await request.json();
    const { messages, category, user_id, session_id } = body;

    const lastUserMsg = [...messages].reverse().find(
      (m: { role: string }) => m.role === "user"
    );
    const query = lastUserMsg?.content || "";

    const history = messages
      .filter((m: { role: string }) => m.role === "user" || m.role === "assistant")
      .slice(-6)
      .map((m: { role: string; content: string }) => ({
        role: m.role,
        content: m.content,
      }));

    const resp = await fetch(`${BACKEND}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        history,
        user_id: user_id || "anonymous",
        session_id: session_id || `web-${Date.now()}`,
      }),
      signal: AbortSignal.timeout(120000),
    });

    if (!resp.ok) {
      throw new Error(`Backend returned ${resp.status}`);
    }

    // 解析 SSE 流: 跟踪 event 类型, 只收集 token 和 sources
    const text = await resp.text();
    let fullAnswer = "";
    let sources: unknown[] = [];
    let currentEvent = "";
    let dataBuffer = "";

    const flushData = () => {
      if (!dataBuffer) return;
      if (currentEvent === "token") {
        fullAnswer += dataBuffer;
      } else if (currentEvent === "sources") {
        try {
          sources = JSON.parse(dataBuffer);
        } catch {
          // 尝试修复 Python-repr 格式的单引号
          try {
            sources = JSON.parse(dataBuffer.replace(/'/g, '"'));
          } catch { /* ignore */ }
        }
      }
      dataBuffer = "";
    };

    for (const line of text.split("\n")) {
      const trimmed = line.trim();

      if (trimmed.startsWith("event:")) {
        flushData();
        currentEvent = trimmed.slice(6).trim();
      } else if (trimmed.startsWith("data:")) {
        const data = trimmed.slice(5);
        // SSE data 可能以空格开头, 单空格时去掉, 多空格保留
        dataBuffer += (dataBuffer ? "\n" : "") + (data.startsWith(" ") ? data.slice(1) : data);
      } else if (!trimmed) {
        flushData();
        currentEvent = "";
      }
    }
    flushData();

    return NextResponse.json({
      reply: fullAnswer || "抱歉，未能获取回答，请稍后重试。",
      sources,
    });
  } catch (error: unknown) {
    const message = error instanceof Error ? error.message : "Unknown error";
    console.error("Chat API error:", message);
    return NextResponse.json(
      { reply: "抱歉，服务暂时不可用，请稍后再试。" },
      { status: 500 }
    );
  }
}
