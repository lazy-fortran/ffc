! All right sides are calculated before the first assignment
program forall_statements
  implicit none
  integer :: a(5)=[1,2,3,4,5], m(4,4), i, j, c(6)=[5,4,3,2,1,0]
  character(3) :: t(3)=['abc','def','ghi']
  type h
    integer :: v
  end type
  type(h) :: s(4)
  integer, target :: w(5)
  integer, pointer :: p(:)
  forall (i=1:4, a(i)>1) a(i+1) = a(i)*10
  print *, a
  m = reshape([(i,i=1,16)],[4,4])
  forall (i=1:4) m(i,i:) = m(i:,i)
  print *, m
  forall (i=1:3) t(i) = t(4-i)(1:i)//t(i)
  print *, t
  forall (i=1:3, j=1:3, i/=j .and. m(i,j)>2) 
    m(i,j) = m(j,i)+1
    c(i+j) = c(7-i-j)+m(i,j)
  end forall
  print *, m, c
  s = [(h(i), i=1,4)]
  forall (i = 1:4) s(i)%v = sum(s(i:)%v)
  print *, s%v
  w = [1,2,3,4,5]
  p => w
  forall (i=1:5) w(i) = p(6-i)
  print *, w
  a = [2, 3, 1, 5, 4]
  forall (i = 1:5) a(a(i)) = i
  print *, a
  forall (i = 1:4)
    forall (j = i:4) m(i, j) = m(j, i) + j
    m(i, 1) = m(i, 4)
  end forall
  print *, m
end program forall_statements
