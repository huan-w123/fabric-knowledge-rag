import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import { Toaster } from "@/components/ui/toaster";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "面料智能顾问 - 面料选购知识问答系统",
  description: "基于AI的面料智能问答系统，涵盖面料知识、规格参数、工艺技术、成本分析与供应链管理，助力商家精准选购面料。",
  keywords: ["面料", "智能问答", "面料选购", "面料知识", "规格参数", "工艺技术", "成本分析", "供应链"],
  authors: [{ name: "面料智能顾问" }],
  icons: {
    icon: "https://z-cdn.chatglm.cn/z-ai/static/logo.svg",
  },
  openGraph: {
    title: "面料智能顾问",
    description: "AI驱动的面料选购知识问答系统",
    type: "website",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="zh-CN" suppressHydrationWarning>
      <body
        className={`${geistSans.variable} ${geistMono.variable} antialiased bg-background text-foreground`}
      >
        {children}
        <Toaster />
      </body>
    </html>
  );
}
