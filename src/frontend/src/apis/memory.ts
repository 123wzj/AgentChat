import { request } from '../utils/request'
import type { ApiResponse } from './agent'

export interface MemoryItem {
  id: string; version: number; value: string; predicate: string; type: string
  scope: string; scope_id: string; status: string; entity_key: string
  sources: Record<string, unknown>[]; purge_status: string
  history?: Record<string, unknown>[]
}
export interface MemoryPreferences { read_enabled: boolean; write_enabled: boolean; scope: 'user' | 'conversation' }
export interface MemoryJob { id: string; kind: string; reason: string; status: string; error: string; start_seq: number; end_seq: number; conversation_id: string }
export const getMemories = (params: Record<string, unknown>) => request<ApiResponse<{items:MemoryItem[];total:number}>>({ url:'/api/v1/memory/items', params })
export const getMemory = (id: string) => request<ApiResponse<MemoryItem>>({ url:`/api/v1/memory/items/${id}` })
export const getMemorySource = (id: string, message: string) => request<ApiResponse<{role:string;content:string;seq:number}>>({ url:`/api/v1/memory/items/${id}/sources/${message}` })
export const createMemory = (data: Record<string, unknown>) => request<ApiResponse<MemoryItem>>({ url:'/api/v1/memory/items', method:'POST', data })
export const updateMemory = (item: MemoryItem, action: string, value?: string) => request<ApiResponse<MemoryItem>>({ url:`/api/v1/memory/items/${item.id}`, method:'PATCH', data:{expected_version:item.version,action,value} })
export const getMemoryPreferences = () => request<ApiResponse<MemoryPreferences>>({ url:'/api/v1/memory/preferences' })
export const saveMemoryPreferences = (data: MemoryPreferences) => request<ApiResponse<MemoryPreferences>>({ url:'/api/v1/memory/preferences', method:'PUT', data })
export const getMemoryJobs = (offset=0) => request<ApiResponse<MemoryJob[]>>({ url:'/api/v1/memory/jobs', params:{offset,limit:30} })
export const retryMemoryJob = (id: string) => request({ url:`/api/v1/memory/jobs/${id}/retry`, method:'POST' })
export const endMemoryActivity = (id: string) => request({ url:`/api/v1/memory/context/${id}/end`, method:'POST' })
