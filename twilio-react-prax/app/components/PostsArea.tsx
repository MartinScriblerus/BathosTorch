import { Post, PostsAreaProps } from "../constants";

export default function PostsArea(props: PostsAreaProps) {
    const {currentUser, posts, names, clickedPost, getSimilarPosts} = props;
    console.log("POSTS??? ", posts);
    return (
        <div 
            className="flex flex-col min-h-[60vh] w-[100%] max-h-60vh"
            style={{background: "rgba(255,255,255,0.078)"}}
        >
            {
                posts?.length && posts.map((post: Post, id: number) => 
                    <div
                        style={{
                            width: "50%",
                            cursor: "pointer",
                            borderRadius: "8px",
                            border: "solid 1px transparent",
                            borderColor: clickedPost == post.author_id ? "#f6f6f6" : "transparent",
                            marginLeft: post.author_id === (currentUser?.id ?? "") ? "0%" : "50%",
                            color: post.author_id === (currentUser?.id ?? "") ? "green" : "blue"
                        }}
                        key={post.id}
                        id={`posts_${post.id}`}
                        onClick={(e: any) => getSimilarPosts(e.target.id.split("_")[e.target.id.split("_").length - 1])}
                    >
                        {names[post.author_id]}:{JSON.stringify(post.text)}
                    </div>
                )
            }
        </div>
    )
}