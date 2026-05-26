---
Task ID: 1
Agent: Main Agent
Task: 面料智能问答系统前端页面开发

Work Log:
- 初始化 Next.js 16 全栈开发环境
- 创建后端 API 路由 /api/chat，集成 z-ai-web-dev-sdk 大模型
- 设计并实现面料智能顾问前端页面，包含：
  - 左侧知识库分类侧边栏（面料知识、规格参数、工艺技术、成本分析、供应链）
  - AI 对话聊天界面，支持消息历史和实时回复
  - 快速开始推荐问题和分类专属推荐
  - 响应式设计（移动端 Sheet 抽屉菜单）
  - 自定义滚动条、消息入场动画
  - 暖色系配色（琥珀/橙渐变），专业纺织行业风格
- 更新 layout.tsx 元数据和语言设置

Stage Summary:
- 产出文件: src/app/page.tsx, src/app/api/chat/route.ts, src/app/globals.css, src/app/layout.tsx
- Lint 检查全部通过
- 页面编译正常，开发服务器运行中
