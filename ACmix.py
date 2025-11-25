import torch
import torch.nn as nn
import torch.nn.functional as F
import time

def position(H, W, is_cuda=True):
    if is_cuda:
        loc_w = torch.linspace(-1.0, 1.0, W).cuda().unsqueeze(0).repeat(H, 1)
        loc_h = torch.linspace(-1.0, 1.0, H).cuda().unsqueeze(1).repeat(1, W)
    else:
        loc_w = torch.linspace(-1.0, 1.0, W).unsqueeze(0).repeat(H, 1)
        loc_h = torch.linspace(-1.0, 1.0, H).unsqueeze(1).repeat(1, W)
    loc = torch.cat([loc_w.unsqueeze(0), loc_h.unsqueeze(0)], 0).unsqueeze(0)
    return loc


def stride(x, stride):
    # 从x中每隔 stride 个元素抽取一个元素,沿着高度（h）和宽度（w）两个维度进行下采样,缩小特征图尺寸
    b, c, h, w = x.shape
    return x[:, :, ::stride, ::stride]

def init_rate_half(tensor):
    if tensor is not None:
        tensor.data.fill_(0.5)

def init_rate_0(tensor):
    if tensor is not None:
        tensor.data.fill_(0.)


class ACmix(nn.Module):
    """ 
    ACmix with 2 part: conv + att
    H*W*C -> H*W*C
    """
    def __init__(self, in_planes, out_planes, kernel_att=7, head=4, kernel_conv=3, stride=1, dilation=1):
        """
        初始化各类参数 网络层定义

        in_planes: 输入特征图的通道数
        out_planes: 输出特征图的通道数
        kernel_att: 注意力机制的卷积核大小
        head: 注意力头的数量，用于多头注意力 N
        kernel_conv: 卷积部分的卷积核大小
        stride: 卷积的步幅
        dilation: 卷积的扩张率
        """
        super(ACmix, self).__init__()
        self.in_planes = in_planes
        self.out_planes = out_planes
        self.head = head
        self.kernel_att = kernel_att
        self.kernel_conv = kernel_conv
        self.stride = stride
        self.dilation = dilation

        # con、att加权求和 权重
        self.rate1 = torch.nn.Parameter(torch.Tensor(1))
        self.rate2 = torch.nn.Parameter(torch.Tensor(1))

        # 保持通道一致性: 每个注意力头维度 C/N
        self.head_dim = self.out_planes // self.head

        # 定义3个1*1卷积，用于生成qkv
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=1)
        self.conv2 = nn.Conv2d(in_planes, out_planes, kernel_size=1)
        self.conv3 = nn.Conv2d(in_planes, out_planes, kernel_size=1)

        # 定义了位置编码卷积层 conv_p
        self.conv_p = nn.Conv2d(2, self.head_dim, kernel_size=1)        

        # 定义了注意力填充层、展开层、Softmax
        self.padding_att = (self.dilation * (self.kernel_att - 1) + 1) // 2  # 保持输出的尺寸不变
        self.pad_att = torch.nn.ReflectionPad2d(self.padding_att) # 反射填充：边缘的像素被反射回输入张量中，而不是简单地复制边缘像素

        self.unfold = nn.Unfold(kernel_size=self.kernel_att, padding=0, stride=self.stride) # 将每个滑动窗口内的像素值展平成向量，用于计算注意力权重。在pad_att中进行了填充，因此padding为0
        self.softmax = torch.nn.Softmax(dim=1)
       
        # 全连接层和深度可分离卷积层
        self.fc = nn.Conv2d(3*self.head, self.kernel_conv * self.kernel_conv, kernel_size=1, bias=False)
        self.dep_conv = nn.Conv2d(self.kernel_conv * self.kernel_conv * self.head_dim, out_planes, kernel_size=self.kernel_conv, bias=True, groups=self.head_dim, padding=1, stride=stride)

        # 初始化参数，包括权重和偏置。
        self.reset_parameters()
    

    def reset_parameters(self):
        init_rate_half(self.rate1)
        init_rate_half(self.rate2)
        # 初始化权重矩阵值
        kernel = torch.zeros(self.kernel_conv * self.kernel_conv, self.kernel_conv, self.kernel_conv)
        for i in range(self.kernel_conv * self.kernel_conv):
            kernel[i, i//self.kernel_conv, i%self.kernel_conv] = 1.
        kernel = kernel.squeeze(0).repeat(self.out_planes, 1, 1, 1)
        self.dep_conv.weight = nn.Parameter(data=kernel, requires_grad=True)
        self.dep_conv.bias = init_rate_0(self.dep_conv.bias)

    def forward(self, x):
        q, k, v = self.conv1(x), self.conv2(x), self.conv3(x)
        scaling = float(self.head_dim) ** -0.5 # 缩放因子√dk
        b, c, h, w = q.shape
        h_out, w_out = h//self.stride, w//self.stride


        # attention
        ## positional encoding
        pe = self.conv_p(position(h, w, x.is_cuda))

        ## 张量q重塑为适合多头注意力的形状（改变矩阵维度） [b*head, head_dim, h, w]
        q_att = q.view(b*self.head, self.head_dim, h, w) * scaling 
        k_att = k.view(b*self.head, self.head_dim, h, w)
        v_att = v.view(b*self.head, self.head_dim, h, w)

        if self.stride > 1:
            ## 对q_att 和位置编码张量 pe 进行下采样，以匹配k和v的尺寸
            q_att = stride(q_att, self.stride)
            q_pe = stride(pe, self.stride)
        else:
            ## 步长为1，直接使用位置编码
            q_pe = pe 

        ## 展平成向量矩阵
        unfold_k = self.unfold(self.pad_att(k_att)).view(b*self.head, self.head_dim, self.kernel_att*self.kernel_att, h_out, w_out) # b*head, head_dim, k_att^2, h_out, w_out
        unfold_rpe = self.unfold(self.pad_att(pe)).view(1, self.head_dim, self.kernel_att*self.kernel_att, h_out, w_out) # 1, head_dim, k_att^2, h_out, w_out
        
        ## 将 q_att 与 unfold_k 和位置编码进行点积计算，在第二维度上求和
        ## q_pe 是与查询张量关联的位置编码，unfold_rpe 是相对位置编码，结合使用
        att = (q_att.unsqueeze(2)*(unfold_k + q_pe.unsqueeze(2) - unfold_rpe)).sum(1) # (b*head, head_dim, 1, h_out, w_out) * (b*head, head_dim, k_att^2, h_out, w_out) -> (b*head, k_att^2, h_out, w_out)
        att = self.softmax(att)  # 注意力权重

        out_att = self.unfold(self.pad_att(v_att)).view(b*self.head, self.head_dim, self.kernel_att*self.kernel_att, h_out, w_out) # unflod_v
        out_att = (att.unsqueeze(1) * out_att).sum(2).view(b, self.out_planes, h_out, w_out) #用注意力权重对值张量进行加权求和，生成最终的注意力输出

        # conv
        f_all = self.fc(torch.cat([q.view(b, self.head, self.head_dim, h*w), k.view(b, self.head, self.head_dim, h*w), v.view(b, self.head, self.head_dim, h*w)], 1))
        f_conv = f_all.permute(0, 2, 1, 3).reshape(x.shape[0], -1, x.shape[-2], x.shape[-1])
        
        out_conv = self.dep_conv(f_conv)

        return self.rate1 * out_att + self.rate2 * out_conv