export type User = {
  id: number;
  name: string;
}

export type Post = {
  id: number;
  author_id: number;
  text: string;
  created_at: Date;
  likes: number;
}

export type InputAreaProps = {
    currentText: string;
    handleText: (text: string) => void;
    getStory: (text: string) => void;
}

export type PreviewAreaProps = {
    currentStory: string;
    currentUser: User | undefined;
    postsLength: number;
    updatePosts: (newPost: Post) => void;
}

export type PostsAreaProps = {
    currentUser: User | undefined;
    posts: any;
    names: Record<number, string>;
    clickedPost: number;
    getSimilarPosts: (number: number) => void;
}

export type Story = {
    content: string;
    reasoning: string;
    role: string
}

export const API_BASE_URL = "http://localhost:8000/"

export const GENERATE_STORY = "generate";
export const USERS = "users";
export const POSTS = "posts";
export const SIMILAR = "similar";


export const GET = "GET";
export const POST = "POST";
export const PUT = "PUT";