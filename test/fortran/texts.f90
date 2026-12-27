! Texts: assignment with cut and fill, overlap, comparison, substrings, len, len_trim, index, select case.
program texts
  implicit none
  external :: put_byte
  character(len=6), parameter :: name = 'fortos'
  character(len=*), parameter :: long = 'it''s "all" one  '
  character(len=3), parameter :: table(3) = ['one', 'two', 'six']
  character(len=10) :: a, b
  character(len=1) :: c, letters(5)
  character(len=2) :: pairs(4)
  integer :: i, j
  a = name
  call show(a)
  b = 'abcdefghijklmn'
  call show(b)
  b(2:6) = b(1:5)
  call show(b)
  b(1:5) = b(3:7)
  call show(b)
  i = 4
  b(i:i + 2) = 'z'
  call show(b)
  b(i:) = a
  call show(b)
  b(:i) = '1234567'
  call show(b)
  b(i:i) = '-'
  c = b(i:i)
  call show(c)
  c = 'xyz'
  call show(c)
  c = b
  call show(c)
  b = c
  call show(b)
  call show(b(3:2))
  call show(long)
  call show(long(i:len_trim(long)))
  call number(len(long))
  call number(len_trim(long))
  call number(len_trim('   '))
  call number(len(a(2:i)))
  call number(index(long, 'all'))
  call number(index(long, 'alls'))
  call number(index(long, ''))
  call number(index('aaab', 'ab'))
  call number(index(a, 't'))
  call number(index('a', long))
  call compare('abc', 'abc  ')
  call compare('abc', 'abd')
  call compare('b', 'abd')
  call compare('', ' ')
  call compare('a', 'a!')
  call compare('ab', 'a')
  c = 'k'
  if (c == 'k ') call number(1)
  if ('k ' == c) call number(2)
  if (c < 'l' .and. c >= 'k' .and. c /= 'x') call number(3)
  if (a(1:3) == 'for') call number(4)
  if (a(i:i) == 't') call number(5)
  do i = 1, 3
    call choose(table(i))
    call choose(table(i)(2:2))
  end do
  call choose('two ')
  call choose('')
  do i = 1, 5
    letters(i) = achar(ichar('v') + i - 1)
  end do
  call list(letters)
  call list(letters(2:4))
  call list(letters(i - 1:))
  call list(letters(:0))
  do j = 1, 4
    pairs(j) = letters(j)
    pairs(j)(2:2) = '.'
  end do
  call two(pairs(2:3))
  call show(pairs(4))
contains
  subroutine show(text)
    character(len=*), intent(in) :: text
    integer :: k
    call put_byte(ichar('<'))
    do k = 1, len(text)
      call put_byte(ichar(text(k:k)))
    end do
    call put_byte(ichar('>'))
    call put_byte(10)
  end subroutine show
  recursive subroutine digits(n)
    integer, intent(in) :: n
    if (n > 9) call digits(n/10)
    call put_byte(ichar('0') + mod(n, 10))
  end subroutine digits
  subroutine number(n)
    integer, intent(in) :: n
    call digits(n)
    call put_byte(10)
  end subroutine number
  subroutine compare(x, y)
    character(len=*), intent(in) :: x, y
    integer :: r
    r = 0
    if (x == y) r = r + 1
    if (x /= y) r = r + 2
    if (x < y) r = r + 4
    if (x <= y) r = r + 8
    if (x > y) r = r + 16
    if (x >= y) r = r + 32
    call number(r)
  end subroutine compare
  subroutine choose(x)
    character(len=*), intent(in) :: x
    select case (x)
    case default
      call show('other')
    case ('one', 'six')
      call show('one or six')
    case ('two')
      call show(x)
    case ('n')
      call show('letter n')
    end select
    if (len(x) == 0) return
    select case (x(1:1))
    case ('a':'n', 'x')
      call show('a to n')
    case ('o')
      call show('o')
    case ('p':'w')
      call show('later')
    end select
  end subroutine choose
  subroutine list(x)
    character(len=1), intent(in) :: x(:)
    integer :: k
    do k = 1, size(x)
      call put_byte(ichar(x(k)))
    end do
    call number(size(x))
  end subroutine list
  subroutine two(x)
    character(len=2), intent(inout) :: x(:)
    integer :: k
    do k = 1, size(x)
      call show(x(k))
      x(k)(1:1) = '#'
    end do
    call show(x(size(x)))
  end subroutine two
end program texts
