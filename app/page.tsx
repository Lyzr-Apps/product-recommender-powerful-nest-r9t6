'use client'

import React, { useState, useEffect, useRef, useCallback } from 'react'
import { callAIAgent, extractText } from '@/lib/aiAgent'
import { useRAGKnowledgeBase, uploadAndTrainDocument, getDocuments, deleteDocuments, validateFile } from '@/lib/ragKnowledgeBase'
import { cn, generateUUID } from '@/lib/utils'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Sheet, SheetContent, SheetHeader, SheetTitle, SheetTrigger } from '@/components/ui/sheet'
import { Switch } from '@/components/ui/switch'
import {
  FiSend, FiPlus, FiTrash2, FiMenu, FiX, FiDatabase,
  FiUploadCloud, FiFile, FiMessageSquare, FiClock,
  FiTag, FiDollarSign,
  FiCheckCircle, FiAlertCircle, FiLoader, FiShoppingBag,
  FiPackage
} from 'react-icons/fi'

// ===================== CONSTANTS =====================
const AGENT_ID = '699c27dee413c889bdd195ff'
const RAG_ID = '699c27cab45a5c2df18cde44'
const STORAGE_KEY = 'product-advisor-conversations'

// ===================== TYPES =====================
interface Recommendation {
  product_name: string
  description: string
  key_features: string[]
  price: string
  recommendation_tag: string
}

interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  recommendations?: Recommendation[]
  has_recommendations?: boolean
  timestamp: string
}

interface Conversation {
  id: string
  title: string
  messages: Message[]
  createdAt: string
  updatedAt: string
}

// ===================== SAMPLE DATA =====================
const SAMPLE_MESSAGES: Message[] = [
  {
    id: 'sample-1',
    role: 'user',
    content: 'I\'m looking for a quality leather wallet, something durable and classic.',
    timestamp: new Date(Date.now() - 120000).toISOString(),
  },
  {
    id: 'sample-2',
    role: 'assistant',
    content: 'Based on your preference for quality craftsmanship and classic style, I have some excellent leather wallet recommendations for you. Each of these is handcrafted from full-grain leather and built to last.',
    has_recommendations: true,
    recommendations: [
      {
        product_name: 'Heritage Bifold Wallet',
        description: 'A timeless bifold wallet crafted from Italian full-grain leather with hand-stitched edges. Ages beautifully with a rich patina over time.',
        key_features: ['Full-grain Italian leather', 'Hand-stitched edges', '8 card slots + 2 bill compartments', 'RFID blocking technology'],
        price: '$89.00',
        recommendation_tag: 'Best Match',
      },
      {
        product_name: 'Artisan Slim Card Holder',
        description: 'Minimalist card holder made from vegetable-tanned leather. Perfect for those who prefer a sleek, pocket-friendly design.',
        key_features: ['Vegetable-tanned leather', 'Slim profile design', '6 card slots', 'Pull-tab for quick access'],
        price: '$49.00',
        recommendation_tag: 'Budget Pick',
      },
      {
        product_name: 'Executive Long Wallet',
        description: 'Premium long wallet with multiple compartments. Ideal for the organized professional who needs space for cards, cash, and receipts.',
        key_features: ['Premium Horween leather', '12 card slots', 'Zippered coin pocket', 'Passport-size interior'],
        price: '$149.00',
        recommendation_tag: 'Premium Choice',
      },
    ],
    timestamp: new Date(Date.now() - 60000).toISOString(),
  },
]

const SAMPLE_CONVERSATIONS: Conversation[] = [
  {
    id: 'sample-conv-1',
    title: 'Leather wallet recommendations',
    messages: SAMPLE_MESSAGES,
    createdAt: new Date(Date.now() - 3600000).toISOString(),
    updatedAt: new Date(Date.now() - 60000).toISOString(),
  },
  {
    id: 'sample-conv-2',
    title: 'Gift ideas for anniversary',
    messages: [
      {
        id: 'sc2-1',
        role: 'user',
        content: 'Looking for anniversary gift ideas',
        timestamp: new Date(Date.now() - 86400000).toISOString(),
      },
    ],
    createdAt: new Date(Date.now() - 86400000).toISOString(),
    updatedAt: new Date(Date.now() - 86400000).toISOString(),
  },
]

// ===================== HELPER: PARSE AGENT RESPONSE =====================
function parseAgentResponse(result: any): { response: string; recommendations: Recommendation[]; has_recommendations: boolean } {
  const fallback = { response: '', recommendations: [], has_recommendations: false }

  try {
    // Strategy 1: Direct structured result
    const agentResult = result?.response?.result
    if (agentResult && typeof agentResult === 'object' && !Array.isArray(agentResult)) {
      const resp = agentResult?.response
      const recs = agentResult?.recommendations
      const hasRec = agentResult?.has_recommendations
      if (typeof resp === 'string') {
        return {
          response: resp,
          recommendations: Array.isArray(recs) ? recs : [],
          has_recommendations: hasRec === true || (Array.isArray(recs) && recs.length > 0),
        }
      }
    }

    // Strategy 2: Result is a JSON string
    if (typeof agentResult === 'string') {
      try {
        const parsed = JSON.parse(agentResult)
        if (parsed && typeof parsed === 'object') {
          return {
            response: parsed.response ?? '',
            recommendations: Array.isArray(parsed.recommendations) ? parsed.recommendations : [],
            has_recommendations: parsed.has_recommendations === true || (Array.isArray(parsed.recommendations) && parsed.recommendations.length > 0),
          }
        }
      } catch {
        // Not valid JSON string, continue
      }
    }

    // Strategy 3: Extract from text response (may contain JSON in markdown code blocks)
    const textResponse = extractText(result?.response ?? {})
    if (textResponse) {
      // Try extracting JSON from markdown code blocks
      const jsonBlockMatch = textResponse.match(/```(?:json)?\s*([\s\S]*?)```/)
      if (jsonBlockMatch?.[1]) {
        try {
          const parsed = JSON.parse(jsonBlockMatch[1].trim())
          if (parsed && typeof parsed === 'object') {
            return {
              response: parsed.response ?? textResponse,
              recommendations: Array.isArray(parsed.recommendations) ? parsed.recommendations : [],
              has_recommendations: parsed.has_recommendations === true || (Array.isArray(parsed.recommendations) && parsed.recommendations.length > 0),
            }
          }
        } catch {
          // Not valid JSON in code block
        }
      }

      // Try parsing the entire text as JSON
      try {
        const parsed = JSON.parse(textResponse)
        if (parsed && typeof parsed === 'object') {
          return {
            response: parsed.response ?? '',
            recommendations: Array.isArray(parsed.recommendations) ? parsed.recommendations : [],
            has_recommendations: parsed.has_recommendations === true || (Array.isArray(parsed.recommendations) && parsed.recommendations.length > 0),
          }
        }
      } catch {
        // Not JSON, use as text
      }

      // Try to find raw JSON object in text
      const jsonObjMatch = textResponse.match(/\{[\s\S]*"response"[\s\S]*\}/)
      if (jsonObjMatch?.[0]) {
        try {
          const parsed = JSON.parse(jsonObjMatch[0])
          return {
            response: parsed.response ?? textResponse,
            recommendations: Array.isArray(parsed.recommendations) ? parsed.recommendations : [],
            has_recommendations: parsed.has_recommendations === true || (Array.isArray(parsed.recommendations) && parsed.recommendations.length > 0),
          }
        } catch {
          // fallthrough
        }
      }

      // Fallback: plain text response
      return { response: textResponse, recommendations: [], has_recommendations: false }
    }

    // Strategy 4: Check result.response.message
    const msg = result?.response?.message
    if (typeof msg === 'string' && msg.length > 0) {
      return { response: msg, recommendations: [], has_recommendations: false }
    }

    return fallback
  } catch {
    return fallback
  }
}

// ===================== HELPER: RENDER MARKDOWN =====================
function formatInline(text: string) {
  const parts = text.split(/\*\*(.*?)\*\*/g)
  if (parts.length === 1) return text
  return parts.map((part, i) =>
    i % 2 === 1 ? (
      <strong key={i} className="font-semibold">
        {part}
      </strong>
    ) : (
      <React.Fragment key={i}>{part}</React.Fragment>
    )
  )
}

function renderMarkdown(text: string) {
  if (!text) return null
  return (
    <div className="space-y-1.5">
      {text.split('\n').map((line, i) => {
        if (line.startsWith('### '))
          return (
            <h4 key={i} className="font-semibold text-sm mt-3 mb-1 font-serif">
              {line.slice(4)}
            </h4>
          )
        if (line.startsWith('## '))
          return (
            <h3 key={i} className="font-semibold text-base mt-3 mb-1 font-serif">
              {line.slice(3)}
            </h3>
          )
        if (line.startsWith('# '))
          return (
            <h2 key={i} className="font-bold text-lg mt-4 mb-2 font-serif">
              {line.slice(2)}
            </h2>
          )
        if (line.startsWith('- ') || line.startsWith('* '))
          return (
            <li key={i} className="ml-4 list-disc text-sm leading-relaxed">
              {formatInline(line.slice(2))}
            </li>
          )
        if (/^\d+\.\s/.test(line))
          return (
            <li key={i} className="ml-4 list-decimal text-sm leading-relaxed">
              {formatInline(line.replace(/^\d+\.\s/, ''))}
            </li>
          )
        if (!line.trim()) return <div key={i} className="h-1" />
        return (
          <p key={i} className="text-sm leading-relaxed">
            {formatInline(line)}
          </p>
        )
      })}
    </div>
  )
}

// ===================== ERROR BOUNDARY =====================
class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { hasError: boolean; error: string }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props)
    this.state = { hasError: false, error: '' }
  }
  static getDerivedStateFromError(error: Error) {
    return { hasError: true, error: error.message }
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen flex items-center justify-center bg-background text-foreground">
          <div className="text-center p-8 max-w-md">
            <h2 className="text-xl font-semibold mb-2 font-serif">Something went wrong</h2>
            <p className="text-muted-foreground mb-4 text-sm">{this.state.error}</p>
            <button
              onClick={() => this.setState({ hasError: false, error: '' })}
              className="px-4 py-2 bg-primary text-primary-foreground rounded-md text-sm"
            >
              Try again
            </button>
          </div>
        </div>
      )
    }
    return this.props.children
  }
}

// ===================== TYPING INDICATOR =====================
function TypingIndicator() {
  return (
    <div className="flex items-start gap-3 px-4 py-2">
      <div className="w-8 h-8 rounded-full bg-primary/10 flex items-center justify-center flex-shrink-0">
        <FiPackage className="w-4 h-4 text-primary" />
      </div>
      <div className="bg-card rounded-2xl rounded-tl-sm px-4 py-3 shadow-sm border border-border/30">
        <div className="flex items-center gap-1.5">
          <div className="w-2 h-2 rounded-full bg-primary/50 animate-bounce" />
          <div className="w-2 h-2 rounded-full bg-primary/50 animate-bounce" style={{ animationDelay: '0.15s' }} />
          <div className="w-2 h-2 rounded-full bg-primary/50 animate-bounce" style={{ animationDelay: '0.3s' }} />
        </div>
      </div>
    </div>
  )
}

// ===================== PRODUCT CARD =====================
function ProductCard({ rec }: { rec: Recommendation }) {
  const tagColor = (rec.recommendation_tag ?? '').toLowerCase().includes('best')
    ? 'bg-accent text-accent-foreground'
    : (rec.recommendation_tag ?? '').toLowerCase().includes('premium')
    ? 'bg-primary text-primary-foreground'
    : 'bg-secondary text-secondary-foreground'

  return (
    <Card className="overflow-hidden transition-all duration-300 hover:shadow-lg hover:-translate-y-0.5 border-border/40 bg-card">
      <CardHeader className="pb-2 pt-4 px-4">
        <div className="flex items-start justify-between gap-2">
          <CardTitle className="text-base font-serif font-semibold leading-tight">
            {rec.product_name ?? 'Unnamed Product'}
          </CardTitle>
          {rec.recommendation_tag && (
            <Badge className={cn('text-[10px] font-medium whitespace-nowrap flex-shrink-0 px-2 py-0.5', tagColor)}>
              <FiTag className="w-3 h-3 mr-1" />
              {rec.recommendation_tag}
            </Badge>
          )}
        </div>
      </CardHeader>
      <CardContent className="px-4 pb-4 space-y-3">
        {rec.description && (
          <p className="text-sm text-muted-foreground leading-relaxed">
            {rec.description}
          </p>
        )}
        {Array.isArray(rec.key_features) && rec.key_features.length > 0 && (
          <ul className="space-y-1">
            {rec.key_features.map((feature, idx) => (
              <li key={idx} className="flex items-start gap-2 text-sm">
                <FiCheckCircle className="w-3.5 h-3.5 text-accent mt-0.5 flex-shrink-0" />
                <span className="leading-relaxed">{feature}</span>
              </li>
            ))}
          </ul>
        )}
        {rec.price && (
          <div className="flex items-center gap-1.5 pt-1 border-t border-border/20">
            <FiDollarSign className="w-4 h-4 text-primary" />
            <span className="text-lg font-serif font-semibold text-primary">{rec.price}</span>
          </div>
        )}
      </CardContent>
    </Card>
  )
}

// ===================== SUGGESTION CHIPS =====================
function SuggestionChips({ onSelect }: { onSelect: (text: string) => void }) {
  const suggestions = [
    'Show me popular products',
    'Help me compare options',
    'What\'s new in your catalog?',
    'I need a recommendation',
  ]
  return (
    <div className="flex flex-wrap gap-2 mt-4">
      {suggestions.map((text) => (
        <button
          key={text}
          onClick={() => onSelect(text)}
          className="px-4 py-2 text-sm rounded-full border border-primary/30 text-primary bg-primary/5 hover:bg-primary/10 hover:border-primary/50 transition-all duration-200 cursor-pointer"
        >
          {text}
        </button>
      ))}
    </div>
  )
}

// ===================== WELCOME SCREEN =====================
function WelcomeScreen({ onSelectSuggestion }: { onSelectSuggestion: (text: string) => void }) {
  return (
    <div className="flex-1 flex items-center justify-center px-4">
      <div className="text-center max-w-lg">
        <div className="w-16 h-16 mx-auto mb-6 rounded-2xl bg-primary/10 flex items-center justify-center">
          <FiShoppingBag className="w-8 h-8 text-primary" />
        </div>
        <h2 className="text-2xl font-serif font-semibold text-foreground mb-3">
          Welcome to Product Advisor
        </h2>
        <p className="text-muted-foreground leading-relaxed mb-6">
          Tell me what you are looking for, and I will find the perfect product for you.
          I can search our catalog, compare options, and provide personalized recommendations.
        </p>
        <SuggestionChips onSelect={onSelectSuggestion} />
      </div>
    </div>
  )
}

// ===================== MESSAGE BUBBLE =====================
function MessageBubble({ message }: { message: Message }) {
  const isUser = message.role === 'user'

  return (
    <div className={cn('flex gap-3 px-4 py-2', isUser ? 'justify-end' : 'justify-start')}>
      {!isUser && (
        <div className="w-8 h-8 rounded-full bg-primary/10 flex items-center justify-center flex-shrink-0 mt-1">
          <FiPackage className="w-4 h-4 text-primary" />
        </div>
      )}
      <div className={cn('max-w-[85%] md:max-w-[70%] space-y-3', isUser ? 'items-end' : 'items-start')}>
        <div
          className={cn(
            'rounded-2xl px-4 py-3 text-sm',
            isUser
              ? 'bg-primary text-primary-foreground rounded-tr-sm shadow-md'
              : 'bg-card border border-border/30 rounded-tl-sm shadow-sm'
          )}
        >
          {isUser ? (
            <p className="leading-relaxed">{message.content}</p>
          ) : (
            renderMarkdown(message.content)
          )}
        </div>
        {!isUser && message.has_recommendations && Array.isArray(message.recommendations) && message.recommendations.length > 0 && (
          <div className="grid grid-cols-1 gap-3 w-full">
            {message.recommendations.map((rec, idx) => (
              <ProductCard key={idx} rec={rec} />
            ))}
          </div>
        )}
        <span className="text-[10px] text-muted-foreground px-1">
          {formatTimestamp(message.timestamp)}
        </span>
      </div>
    </div>
  )
}

// ===================== TIMESTAMP FORMATTER =====================
function formatTimestamp(ts: string): string {
  try {
    const date = new Date(ts)
    if (isNaN(date.getTime())) return ''
    const now = new Date()
    const diff = now.getTime() - date.getTime()
    if (diff < 60000) return 'Just now'
    if (diff < 3600000) return `${Math.floor(diff / 60000)}m ago`
    if (diff < 86400000) return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    return date.toLocaleDateString([], { month: 'short', day: 'numeric' })
  } catch {
    return ''
  }
}

// ===================== KNOWLEDGE BASE PANEL =====================
function KnowledgeBasePanel() {
  const { documents, loading, error, fetchDocuments, uploadDocument, removeDocuments } = useRAGKnowledgeBase()
  const [uploadStatus, setUploadStatus] = useState<string | null>(null)
  const [uploadError, setUploadError] = useState<string | null>(null)
  const [uploading, setUploading] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    fetchDocuments(RAG_ID)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const handleFileUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return
    const file = files[0]
    const validation = validateFile(file)
    if (!validation.valid) {
      setUploadError(validation.error ?? 'Invalid file type')
      return
    }
    setUploading(true)
    setUploadStatus('Uploading and training...')
    setUploadError(null)
    const result = await uploadDocument(RAG_ID, file)
    if (result.success) {
      setUploadStatus('Document uploaded successfully!')
      setTimeout(() => setUploadStatus(null), 3000)
    } else {
      setUploadError(result.error ?? 'Upload failed')
    }
    setUploading(false)
  }

  const handleDelete = async (fileName: string) => {
    await removeDocuments(RAG_ID, [fileName])
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setDragOver(false)
    handleFileUpload(e.dataTransfer.files)
  }

  return (
    <div className="space-y-6 p-1">
      {/* Upload Area */}
      <div
        className={cn(
          'border-2 border-dashed rounded-xl p-6 text-center transition-colors cursor-pointer',
          dragOver ? 'border-primary bg-primary/5' : 'border-border/50 hover:border-primary/40'
        )}
        onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.docx,.txt"
          className="hidden"
          onChange={(e) => handleFileUpload(e.target.files)}
        />
        <FiUploadCloud className="w-8 h-8 mx-auto mb-3 text-muted-foreground" />
        <p className="text-sm font-medium text-foreground">
          Drop files here or click to browse
        </p>
        <p className="text-xs text-muted-foreground mt-1">
          Supports PDF, DOCX, TXT
        </p>
      </div>

      {/* Upload Status */}
      {uploading && (
        <div className="flex items-center gap-2 text-sm text-primary">
          <FiLoader className="w-4 h-4 animate-spin" />
          <span>{uploadStatus}</span>
        </div>
      )}
      {uploadStatus && !uploading && (
        <div className="flex items-center gap-2 text-sm text-green-600">
          <FiCheckCircle className="w-4 h-4" />
          <span>{uploadStatus}</span>
        </div>
      )}
      {uploadError && (
        <div className="flex items-center gap-2 text-sm text-destructive">
          <FiAlertCircle className="w-4 h-4" />
          <span>{uploadError}</span>
        </div>
      )}

      {/* Documents List */}
      <div>
        <div className="flex items-center justify-between mb-3">
          <h4 className="text-sm font-semibold font-serif text-foreground">Uploaded Documents</h4>
          <Button
            variant="ghost"
            size="sm"
            onClick={() => fetchDocuments(RAG_ID)}
            disabled={loading}
            className="text-xs"
          >
            {loading ? <FiLoader className="w-3 h-3 animate-spin" /> : 'Refresh'}
          </Button>
        </div>
        {error && (
          <div className="text-sm text-destructive mb-2 flex items-center gap-1">
            <FiAlertCircle className="w-3 h-3" />
            {error}
          </div>
        )}
        {loading && !documents ? (
          <div className="space-y-2">
            {[1, 2, 3].map((n) => (
              <div key={n} className="h-12 rounded-lg bg-muted animate-pulse" />
            ))}
          </div>
        ) : Array.isArray(documents) && documents.length > 0 ? (
          <div className="space-y-2">
            {documents.map((doc, idx) => (
              <div
                key={doc.id ?? idx}
                className="flex items-center justify-between p-3 rounded-lg bg-secondary/50 border border-border/20"
              >
                <div className="flex items-center gap-3 min-w-0">
                  <FiFile className="w-4 h-4 text-primary flex-shrink-0" />
                  <div className="min-w-0">
                    <p className="text-sm font-medium truncate">{doc.fileName}</p>
                    <p className="text-xs text-muted-foreground">
                      {doc.fileType?.toUpperCase() ?? 'FILE'}
                      {doc.status ? ` -- ${doc.status}` : ''}
                    </p>
                  </div>
                </div>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => handleDelete(doc.fileName)}
                  className="text-destructive hover:text-destructive hover:bg-destructive/10 flex-shrink-0"
                >
                  <FiTrash2 className="w-4 h-4" />
                </Button>
              </div>
            ))}
          </div>
        ) : (
          <div className="text-center py-6 text-muted-foreground">
            <FiDatabase className="w-6 h-6 mx-auto mb-2 opacity-50" />
            <p className="text-sm">No documents uploaded yet</p>
            <p className="text-xs mt-1">Upload product catalogs to enhance recommendations</p>
          </div>
        )}
      </div>
    </div>
  )
}

// ===================== SIDEBAR =====================
function ConversationSidebar({
  conversations,
  activeId,
  onSelect,
  onNew,
  onDelete,
}: {
  conversations: Conversation[]
  activeId: string | null
  onSelect: (id: string) => void
  onNew: () => void
  onDelete: (id: string) => void
}) {
  return (
    <div className="flex flex-col h-full">
      <div className="p-4 border-b border-border/20">
        <Button onClick={onNew} className="w-full gap-2" size="sm">
          <FiPlus className="w-4 h-4" />
          New Chat
        </Button>
      </div>
      <ScrollArea className="flex-1">
        <div className="p-2 space-y-1">
          {conversations.length === 0 ? (
            <div className="text-center py-8 px-4 text-muted-foreground">
              <FiMessageSquare className="w-5 h-5 mx-auto mb-2 opacity-50" />
              <p className="text-xs">No conversations yet</p>
            </div>
          ) : (
            conversations.map((conv) => {
              const firstUserMsg = conv.messages.find((m) => m.role === 'user')
              const preview = firstUserMsg?.content ?? conv.title
              return (
                <button
                  key={conv.id}
                  onClick={() => onSelect(conv.id)}
                  className={cn(
                    'w-full text-left p-3 rounded-lg transition-colors group relative',
                    activeId === conv.id
                      ? 'bg-primary/10 border border-primary/20'
                      : 'hover:bg-secondary/60'
                  )}
                >
                  <p className="text-sm font-medium truncate pr-6">{conv.title}</p>
                  <p className="text-xs text-muted-foreground truncate mt-0.5">{preview.slice(0, 50)}</p>
                  <span className="text-[10px] text-muted-foreground mt-1 flex items-center gap-1">
                    <FiClock className="w-3 h-3" />
                    {formatTimestamp(conv.updatedAt)}
                  </span>
                  <button
                    onClick={(e) => { e.stopPropagation(); onDelete(conv.id) }}
                    className="absolute top-3 right-2 opacity-0 group-hover:opacity-100 transition-opacity text-muted-foreground hover:text-destructive"
                    aria-label="Delete conversation"
                  >
                    <FiTrash2 className="w-3.5 h-3.5" />
                  </button>
                </button>
              )
            })
          )}
        </div>
      </ScrollArea>
    </div>
  )
}

// ===================== AGENT STATUS =====================
function AgentStatus({ activeAgentId }: { activeAgentId: string | null }) {
  const isActive = activeAgentId === AGENT_ID
  return (
    <div className="px-4 py-3 bg-card border-t border-border/20">
      <div className="flex items-center gap-2">
        <div className={cn('w-2 h-2 rounded-full flex-shrink-0', isActive ? 'bg-accent animate-pulse' : 'bg-muted-foreground/30')} />
        <div className="min-w-0">
          <p className="text-xs font-medium truncate">Product Recommendation Agent</p>
          <p className="text-[10px] text-muted-foreground">{isActive ? 'Processing...' : 'Ready'}</p>
        </div>
      </div>
    </div>
  )
}

// ===================== MAIN PAGE =====================
export default function Page() {
  // State
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null)
  const [inputValue, setInputValue] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [activeAgentId, setActiveAgentId] = useState<string | null>(null)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [sampleMode, setSampleMode] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)

  const messagesEndRef = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const [mounted, setMounted] = useState(false)

  // Load conversations from localStorage
  useEffect(() => {
    setMounted(true)
    try {
      const stored = localStorage.getItem(STORAGE_KEY)
      if (stored) {
        const parsed = JSON.parse(stored)
        if (Array.isArray(parsed)) {
          setConversations(parsed)
          if (parsed.length > 0) {
            setActiveConversationId(parsed[0].id)
          }
        }
      }
    } catch {
      // Ignore parse errors
    }
  }, [])

  // Save conversations to localStorage
  useEffect(() => {
    if (mounted && !sampleMode) {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations))
      } catch {
        // Ignore storage errors
      }
    }
  }, [conversations, mounted, sampleMode])

  // Auto-scroll to bottom
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [conversations, activeConversationId, isLoading])

  // Get active conversation
  const displayConversations = sampleMode ? SAMPLE_CONVERSATIONS : conversations
  const activeConv = displayConversations.find((c) => c.id === activeConversationId) ?? null
  const currentMessages = activeConv?.messages ?? []

  // Auto-resize textarea
  const handleTextareaChange = useCallback((e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setInputValue(e.target.value)
    const target = e.target
    target.style.height = 'auto'
    target.style.height = Math.min(target.scrollHeight, 120) + 'px'
  }, [])

  // New conversation
  const startNewChat = useCallback(() => {
    if (sampleMode) return
    const newId = generateUUID()
    const newConv: Conversation = {
      id: newId,
      title: 'New conversation',
      messages: [],
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    }
    setConversations((prev) => [newConv, ...prev])
    setActiveConversationId(newId)
    setSidebarOpen(false)
    setErrorMessage(null)
  }, [sampleMode])

  // Select conversation
  const selectConversation = useCallback((id: string) => {
    setActiveConversationId(id)
    setSidebarOpen(false)
    setErrorMessage(null)
  }, [])

  // Delete conversation
  const deleteConversation = useCallback((id: string) => {
    if (sampleMode) return
    setConversations((prev) => prev.filter((c) => c.id !== id))
    if (activeConversationId === id) {
      setActiveConversationId(null)
    }
  }, [activeConversationId, sampleMode])

  // Send message
  const sendMessage = useCallback(async (text: string) => {
    const trimmed = text.trim()
    if (!trimmed || isLoading || sampleMode) return

    setErrorMessage(null)
    setInputValue('')
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
    }

    const userMsg: Message = {
      id: generateUUID(),
      role: 'user',
      content: trimmed,
      timestamp: new Date().toISOString(),
    }

    let convId = activeConversationId
    if (!convId) {
      const newId = generateUUID()
      const newConv: Conversation = {
        id: newId,
        title: trimmed.slice(0, 50),
        messages: [userMsg],
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
      }
      setConversations((prev) => [newConv, ...prev])
      setActiveConversationId(newId)
      convId = newId
    } else {
      setConversations((prev) =>
        prev.map((c) => {
          if (c.id === convId) {
            const isFirstMessage = c.messages.length === 0
            return {
              ...c,
              title: isFirstMessage ? trimmed.slice(0, 50) : c.title,
              messages: [...c.messages, userMsg],
              updatedAt: new Date().toISOString(),
            }
          }
          return c
        })
      )
    }

    setIsLoading(true)
    setActiveAgentId(AGENT_ID)

    try {
      const result = await callAIAgent(trimmed, AGENT_ID)
      const parsed = parseAgentResponse(result)

      const assistantMsg: Message = {
        id: generateUUID(),
        role: 'assistant',
        content: parsed.response || 'I received your message but could not generate a proper response. Please try again.',
        recommendations: parsed.recommendations,
        has_recommendations: parsed.has_recommendations,
        timestamp: new Date().toISOString(),
      }

      setConversations((prev) =>
        prev.map((c) => {
          if (c.id === convId) {
            return {
              ...c,
              messages: [...c.messages, assistantMsg],
              updatedAt: new Date().toISOString(),
            }
          }
          return c
        })
      )
    } catch (err) {
      setErrorMessage('Failed to get a response. Please try again.')
    } finally {
      setIsLoading(false)
      setActiveAgentId(null)
    }
  }, [isLoading, sampleMode, activeConversationId])

  // Handle Enter key
  const handleKeyDown = useCallback((e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage(inputValue)
    }
  }, [inputValue, sendMessage])

  if (!mounted) {
    return (
      <div className="min-h-screen bg-background flex items-center justify-center">
        <FiLoader className="w-6 h-6 animate-spin text-primary" />
      </div>
    )
  }

  return (
    <ErrorBoundary>
      <div className="min-h-screen h-screen bg-background text-foreground flex flex-col">
        {/* ============ HEADER ============ */}
        <header className="h-14 flex-shrink-0 bg-card border-b border-border/30 flex items-center justify-between px-4 shadow-sm z-20">
          <div className="flex items-center gap-3">
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setSidebarOpen(!sidebarOpen)}
              className="lg:hidden"
              aria-label="Toggle sidebar"
            >
              {sidebarOpen ? <FiX className="w-5 h-5" /> : <FiMenu className="w-5 h-5" />}
            </Button>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setSidebarOpen(!sidebarOpen)}
              className="hidden lg:flex"
              aria-label="Toggle sidebar"
            >
              <FiMenu className="w-5 h-5" />
            </Button>
            <div className="flex items-center gap-2">
              <FiShoppingBag className="w-5 h-5 text-primary" />
              <h1 className="text-lg font-serif font-semibold tracking-wide text-foreground">
                Product Advisor
              </h1>
            </div>
          </div>
          <div className="flex items-center gap-2">
            {/* Sample Data Toggle */}
            <div className="flex items-center gap-2 mr-2">
              <span className="text-xs text-muted-foreground hidden sm:inline">Sample Data</span>
              <Switch
                checked={sampleMode}
                onCheckedChange={(checked) => {
                  setSampleMode(checked)
                  if (checked) {
                    setActiveConversationId(SAMPLE_CONVERSATIONS[0]?.id ?? null)
                  } else {
                    setActiveConversationId(conversations[0]?.id ?? null)
                  }
                }}
              />
            </div>
            <Button
              variant="ghost"
              size="sm"
              onClick={startNewChat}
              className="gap-1.5"
            >
              <FiPlus className="w-4 h-4" />
              <span className="hidden sm:inline text-sm">New Chat</span>
            </Button>
            <Sheet>
              <SheetTrigger asChild>
                <Button variant="ghost" size="sm" aria-label="Knowledge Base">
                  <FiDatabase className="w-4 h-4" />
                </Button>
              </SheetTrigger>
              <SheetContent className="w-[400px] sm:w-[440px]">
                <SheetHeader>
                  <SheetTitle className="font-serif">Knowledge Base</SheetTitle>
                </SheetHeader>
                <div className="mt-4">
                  <KnowledgeBasePanel />
                </div>
              </SheetContent>
            </Sheet>
          </div>
        </header>

        {/* ============ MAIN LAYOUT ============ */}
        <div className="flex-1 flex overflow-hidden relative">
          {/* ---- SIDEBAR (Desktop) ---- */}
          <div className={cn(
            'hidden lg:flex flex-col w-72 border-r border-border/20 bg-card/50 flex-shrink-0 transition-all duration-300',
            sidebarOpen ? 'lg:flex' : 'lg:hidden'
          )}>
            <ConversationSidebar
              conversations={displayConversations}
              activeId={activeConversationId}
              onSelect={selectConversation}
              onNew={startNewChat}
              onDelete={deleteConversation}
            />
            <AgentStatus activeAgentId={activeAgentId} />
          </div>

          {/* ---- SIDEBAR (Mobile Overlay) ---- */}
          {sidebarOpen && (
            <div className="lg:hidden absolute inset-0 z-30 flex">
              <div className="w-72 bg-card border-r border-border/20 flex flex-col shadow-xl">
                <ConversationSidebar
                  conversations={displayConversations}
                  activeId={activeConversationId}
                  onSelect={selectConversation}
                  onNew={startNewChat}
                  onDelete={deleteConversation}
                />
                <AgentStatus activeAgentId={activeAgentId} />
              </div>
              <div
                className="flex-1 bg-foreground/20 backdrop-blur-sm"
                onClick={() => setSidebarOpen(false)}
              />
            </div>
          )}

          {/* ---- CHAT AREA ---- */}
          <div className="flex-1 flex flex-col min-w-0">
            {/* Messages */}
            {currentMessages.length === 0 && !isLoading ? (
              <WelcomeScreen onSelectSuggestion={(text) => sendMessage(text)} />
            ) : (
              <ScrollArea className="flex-1">
                <div className="max-w-3xl mx-auto py-4 space-y-1">
                  {currentMessages.map((msg) => (
                    <MessageBubble key={msg.id} message={msg} />
                  ))}
                  {isLoading && <TypingIndicator />}
                  {errorMessage && (
                    <div className="px-4 py-2">
                      <div className="flex items-center gap-2 text-sm text-destructive bg-destructive/10 rounded-lg px-4 py-2">
                        <FiAlertCircle className="w-4 h-4 flex-shrink-0" />
                        {errorMessage}
                      </div>
                    </div>
                  )}
                  <div ref={messagesEndRef} />
                </div>
              </ScrollArea>
            )}

            {/* ---- INPUT BAR ---- */}
            <div className="flex-shrink-0 border-t border-border/20 bg-card/80 backdrop-blur-sm p-3 md:p-4">
              <div className="max-w-3xl mx-auto">
                <div className="flex items-end gap-2 bg-background rounded-xl border border-border/40 shadow-sm focus-within:border-primary/50 focus-within:shadow-md transition-all duration-200 px-3 py-2">
                  <textarea
                    ref={textareaRef}
                    value={inputValue}
                    onChange={handleTextareaChange}
                    onKeyDown={handleKeyDown}
                    placeholder={sampleMode ? 'Toggle off Sample Data to chat...' : 'Ask about products, get recommendations...'}
                    disabled={isLoading || sampleMode}
                    rows={1}
                    className="flex-1 resize-none bg-transparent text-sm text-foreground placeholder:text-muted-foreground focus:outline-none py-1 leading-relaxed max-h-[120px]"
                  />
                  <Button
                    size="sm"
                    onClick={() => sendMessage(inputValue)}
                    disabled={!inputValue.trim() || isLoading || sampleMode}
                    className="rounded-lg h-8 w-8 p-0 flex-shrink-0"
                  >
                    {isLoading ? (
                      <FiLoader className="w-4 h-4 animate-spin" />
                    ) : (
                      <FiSend className="w-4 h-4" />
                    )}
                  </Button>
                </div>
                <div className="flex items-center justify-between mt-1.5 px-1">
                  <p className="text-[10px] text-muted-foreground">
                    Press Enter to send, Shift+Enter for new line
                  </p>
                  <div className="flex items-center gap-1.5">
                    <div className={cn('w-1.5 h-1.5 rounded-full', activeAgentId ? 'bg-accent animate-pulse' : 'bg-muted-foreground/30')} />
                    <span className="text-[10px] text-muted-foreground">
                      {activeAgentId ? 'Agent working...' : 'Agent ready'}
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </ErrorBoundary>
  )
}
